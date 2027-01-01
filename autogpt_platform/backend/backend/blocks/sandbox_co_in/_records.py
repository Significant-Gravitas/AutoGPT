"""The GST Network's records, as Sandbox passes them on, in plain words.

GSTN answers inside Sandbox's `data` with short keys (`lgnm`, `sts`, `rgdt`) and
its own status: `status_cd` "1" with `data`, or "0" with an `error`. Fields it
has nothing for may be missing, null, "" or "-".
"""

import re
from datetime import datetime
from typing import Annotated, Any, TypeVar

from pydantic import BaseModel, BeforeValidator, Field, ValidationError

from backend.util.request import HTTPServerError

from ._errors import TRY_LATER, SandboxError, one_line


def _text(value: object) -> str:
    text = "" if value is None else " ".join(str(value).split())
    return "" if text in ("-", "NA") else text


def _listed(value: object) -> object:
    return value or []


Text = Annotated[str, BeforeValidator(_text)]
Texts = Annotated[list[Text], BeforeValidator(_listed)]
Model = TypeVar("Model", bound=BaseModel)


class GSTPlace(BaseModel):
    address: str = Field(description="The address on one line")
    activity: str = Field(default="", description="What the business does there")


class GSTTaxpayer(BaseModel):
    gstin: str
    legal_name: str = ""
    trade_name: str = ""
    status: str = Field(
        default="",
        description="Active, Cancelled, Suspended, Inactive or Provisional",
    )
    taxpayer_type: str = Field(
        default="", description="Regular, Composition, SEZ Developer and so on"
    )
    constitution: str = Field(
        default="", description="Proprietorship, Private Limited Company and so on"
    )
    registered_on: str = Field(default="", description="YYYY-MM-DD")
    cancelled_on: str = Field(
        default="", description="YYYY-MM-DD; empty unless it was cancelled"
    )
    last_updated: str = Field(default="", description="YYYY-MM-DD")
    nature_of_business: list[str] = Field(default_factory=list)
    e_invoicing: bool | None = Field(
        default=None, description="Whether it is set up for e-invoicing"
    )
    principal_place: GSTPlace | None = None
    additional_places: list[GSTPlace] = Field(default_factory=list)
    state_jurisdiction: str = ""
    centre_jurisdiction: str = ""


class GSTReturnFiling(BaseModel):
    return_type: str = Field(description="GSTR-1, GSTR-3B, GSTR-9 and so on")
    period: str = Field(
        description="The period it covers as YYYY-MM; for a quarter or a year, its "
        "last month"
    )
    filed_on: str = Field(default="", description="YYYY-MM-DD")
    status: str = ""
    arn: str = Field(default="", description="Acknowledgement reference number")
    filed_through: str = Field(
        default="", description="How it was filed: ONLINE, GSP, OFFLINE and so on"
    )
    valid: bool | None = None


def gstn_data(data: Any, not_found: str) -> Any:
    """GSTN's own data, or None for *not_found*, its code for "no record". Any
    other code of its own is a refusal. A list is data as it is: a search that
    finds several records answers with them alone."""
    if isinstance(data, list):
        return data
    reply = parsed(_GSTNReply, data or {})
    refusal = reply.refusal()
    if refusal is None and reply.data is None:
        # Neither an answer nor GSTN's "no record": never read as "none found".
        raise _unreadable()
    if refusal is None:
        return reply.data
    if refusal.code == not_found:
        return None
    raise SandboxError(
        "The GST Network refused the request: "
        f"{one_line(refusal.message) or 'no reason given'} ({refusal.code or '?'})",
        422,
    )


def taxpayer(data: Any) -> GSTTaxpayer:
    return parsed(_RawTaxpayer, data).plain()


def filings(data: Any) -> list[GSTReturnFiling]:
    listed = parsed(_RawFilingList, data).EFiledlist
    found = [raw.plain() for raw in listed]
    return sorted(found, key=lambda one: (one.period, one.return_type), reverse=True)


def return_type_key(value: str) -> str:
    """GSTR-3B, gstr 3b and GSTR3B are one return."""
    return re.sub(r"[^0-9A-Z]", "", value.upper())


def parsed(model: type[Model], data: Any) -> Model:
    try:
        return model.model_validate(data)
    except ValidationError:
        # Validation errors quote the reply, which holds people's details.
        raise _unreadable() from None


def _unreadable() -> HTTPServerError:
    return HTTPServerError(
        f"Sandbox sent a reply that could not be read. {TRY_LATER}", 502
    )


class _GSTNError(BaseModel):
    error_cd: Text = ""
    error_code: Text = ""
    message: Text = ""

    @property
    def code(self) -> str:
        return self.error_cd or self.error_code


class _GSTNReply(BaseModel):
    """`status_cd` with `data` or a nested `error`; the PAN search puts its
    `error_code` and `message` at the top instead."""

    status_cd: Text = ""
    data: Any = None
    error: _GSTNError | None = None
    error_cd: Text = ""
    error_code: Text = ""
    message: Text = ""

    def refusal(self) -> _GSTNError | None:
        if self.error is not None:
            return self.error
        if self.status_cd == "0" or self.error_cd or self.error_code:
            return _GSTNError(
                error_cd=self.error_cd, error_code=self.error_code, message=self.message
            )
        return None


class _RawAddress(BaseModel):
    bno: Text = ""
    bnm: Text = ""
    flno: Text = ""
    st: Text = ""
    locality: Text = ""
    loc: Text = ""
    landMark: Text = ""
    dst: Text = ""
    stcd: Text = ""
    pncd: Text = ""

    def one_line(self) -> str:
        parts = (self.bno, self.bnm, self.flno, self.st, self.locality, self.loc)
        place = (self.landMark, self.dst, self.stcd, self.pncd)
        return ", ".join(dict.fromkeys(part for part in (*parts, *place) if part))


class _RawPlace(BaseModel):
    addr: _RawAddress | None = None
    ntr: Text = ""

    def plain(self) -> GSTPlace | None:
        address = self.addr.one_line() if self.addr else ""
        return GSTPlace(address=address, activity=self.ntr) if address else None


class _RawTaxpayer(BaseModel):
    gstin: Text = ""
    lgnm: Text = ""
    tradeNam: Text = ""
    sts: Text = ""
    dty: Text = ""
    ctb: Text = ""
    rgdt: Text = ""
    cxdt: Text = ""
    lstupdt: Text = ""
    nba: Texts = []
    einvoiceStatus: Text = ""
    pradr: _RawPlace | None = None
    adadr: Annotated[list[_RawPlace], BeforeValidator(_listed)] = []
    stj: Text = ""
    ctj: Text = ""

    def plain(self) -> GSTTaxpayer:
        return GSTTaxpayer(
            gstin=self.gstin,
            legal_name=self.lgnm,
            trade_name=self.tradeNam,
            status=self.sts,
            taxpayer_type=self.dty,
            constitution=self.ctb,
            registered_on=iso_date(self.rgdt),
            cancelled_on=iso_date(self.cxdt),
            last_updated=iso_date(self.lstupdt),
            nature_of_business=self.nba,
            e_invoicing=_yes_no(self.einvoiceStatus),
            principal_place=self.pradr.plain() if self.pradr else None,
            additional_places=[
                place for raw in self.adadr if (place := raw.plain()) is not None
            ],
            state_jurisdiction=self.stj,
            centre_jurisdiction=self.ctj,
        )


class _RawFiling(BaseModel):
    rtntype: Text = ""
    ret_prd: Text = ""
    dof: Text = ""
    status: Text = ""
    arn: Text = ""
    mof: Text = ""
    valid: Text = ""

    def plain(self) -> GSTReturnFiling:
        return GSTReturnFiling(
            return_type=re.sub(r"^([A-Z]+)(\d)", r"\1-\2", self.rtntype.upper()),
            period=_period(self.ret_prd),
            filed_on=iso_date(self.dof),
            status=self.status,
            arn=self.arn,
            filed_through=self.mof,
            valid=_yes_no(self.valid),
        )


class _RawFilingList(BaseModel):
    # Required, and a list: a reply that says nothing about filings can't be
    # read as "none filed". GSTN's RET13510 code is how it says that.
    EFiledlist: list[_RawFiling]


def iso_date(value: str) -> str:
    """GSTN's DD/MM/YYYY or DD-MM-YYYY as YYYY-MM-DD; anything else as it came."""
    for form in ("%d/%m/%Y", "%d-%m-%Y"):
        try:
            return datetime.strptime(value, form).date().isoformat()
        except ValueError:
            continue
    return value


def _period(value: str) -> str:
    """GSTN's return period, MMYYYY, as YYYY-MM."""
    if re.fullmatch(r"(0[1-9]|1[0-2])\d{4}", value):
        return f"{value[2:]}-{value[:2]}"
    return value


def _yes_no(value: str) -> bool | None:
    return {"Y": True, "YES": True, "N": False, "NO": False}.get(value.upper())
