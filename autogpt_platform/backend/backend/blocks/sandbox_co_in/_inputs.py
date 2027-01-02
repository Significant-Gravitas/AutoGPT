"""India's tax identifiers, tidied and checked before a call spends anything.

Sandbox checks each one fully; these catch a typo without a request.
"""

import re
from datetime import date, datetime
from zoneinfo import ZoneInfo

INDIA = ZoneInfo("Asia/Kolkata")
# GST started in July 2017, in financial year 2017-18.
FIRST_GST_YEAR = 2017
MIN_REASON_LENGTH = 20
# Beside the states' 01 to 38: other country, other territory, centre jurisdiction.
SPECIAL_STATE_CODES = frozenset({96, 97, 99})

_PAN = re.compile(r"[A-Z]{5}[0-9]{4}[A-Z]")
_TAN = re.compile(r"[A-Z]{4}[0-9]{5}[A-Z]")
_GSTIN = re.compile(r"[0-9A-Z]{15}")
_FINANCIAL_YEAR = re.compile(r"(?:FY)?(\d{4})(?:[-/](\d{2}|\d{4}))?")
_DATE_FORMATS = ("%Y-%m-%d", "%d/%m/%Y", "%d-%m-%Y")


def gstin(value: str) -> str:
    cleaned = _compact(value)
    if not _GSTIN.fullmatch(cleaned):
        raise ValueError(
            f"{value.strip()!r} is not a GSTIN: a GSTIN has 15 letters and digits, "
            "a two-digit state code, the business's PAN, then three more."
        )
    return cleaned


def pan(value: str) -> str:
    cleaned = _compact(value)
    if not _PAN.fullmatch(cleaned):
        raise ValueError(
            f"{value.strip()!r} is not a PAN: a PAN has five letters, four digits "
            "and a letter."
        )
    return cleaned


def pan_or_tan(value: str) -> dict[str, str]:
    """The request field for a PAN or a TAN, whichever *value* is."""
    cleaned = _compact(value)
    if _PAN.fullmatch(cleaned):
        return {"pan": cleaned}
    if _TAN.fullmatch(cleaned):
        return {"tan": cleaned}
    raise ValueError(
        f"{value.strip()!r} is neither a PAN (five letters, four digits, a letter) "
        "nor a TAN (four letters, five digits, a letter)."
    )


def crn(value: str) -> str:
    cleaned = _compact(value)
    if not re.fullmatch(r"[0-9]{14}", cleaned):
        raise ValueError(
            f"{value.strip()!r} is not a challan reference number (CRN), which has "
            "14 digits."
        )
    return cleaned


def state_code(value: str) -> str:
    cleaned = value.strip()
    number = int(cleaned) if re.fullmatch(r"[0-9]{1,2}", cleaned) else 0
    if not (1 <= number <= 38 or number in SPECIAL_STATE_CODES):
        raise ValueError(
            f"{cleaned!r} is not a GST state code: use the state's two digits, the "
            "first two of its GSTINs, such as 27 for Maharashtra."
        )
    return f"{number:02d}"


def financial_year(value: str, today: date | None = None) -> str:
    """Sandbox's form of an April-to-March year, "FY 2025-26". Empty is this one."""
    current = _year_starting(today or datetime.now(INDIA).date())
    cleaned = _compact(value)
    if not cleaned:
        return _named(current)
    match = _FINANCIAL_YEAR.fullmatch(cleaned)
    start = int(match.group(1)) if match else 0
    end = match.group(2) if match else None
    if not match or (end and not _ends_a_year_after(start, end)):
        raise ValueError(
            f"{value.strip()!r} is not a financial year: write it like 2025-26, "
            "for April 2025 to March 2026."
        )
    if not FIRST_GST_YEAR <= start <= current:
        raise ValueError(
            f"GST returns exist for financial years {_named(FIRST_GST_YEAR)[3:]} "
            f"to {_named(current)[3:]}, so {value.strip()!r} has none."
        )
    return _named(start)


def date_of_birth(value: str) -> str:
    """A date as Sandbox's PAN check takes it, DD/MM/YYYY."""
    cleaned = value.strip()
    for form in _DATE_FORMATS:
        try:
            return datetime.strptime(cleaned, form).strftime("%d/%m/%Y")
        except ValueError:
            continue
    raise ValueError(
        f"{cleaned!r} is not a date: write it as YYYY-MM-DD, or DD/MM/YYYY as on "
        "a PAN card."
    )


def reason_with_consent(consented: bool, reason: str, whose: str, field: str) -> str:
    """Sandbox takes these lookups only with the consent of the person they are
    about, and a reason of at least 20 characters. *field* is the consent
    input's label on the form."""
    if not consented:
        raise ValueError(
            f"Sandbox needs {whose} consent for this lookup. Ask them first, then "
            f"turn on {field}."
        )
    cleaned = " ".join(reason.split())
    if len(cleaned) < MIN_REASON_LENGTH:
        raise ValueError(
            f"Say why you are doing this lookup in at least {MIN_REASON_LENGTH} "
            "characters, such as: checking a supplier before paying them."
        )
    return cleaned


def _compact(value: str) -> str:
    return re.sub(r"\s+", "", value).upper()


def _ends_a_year_after(start: int, end: str) -> bool:
    """Whether *end*, written as 26 or as 2026, is the year after *start*."""
    following = start + 1
    return int(end) == (following if len(end) == 4 else following % 100)


def _year_starting(day: date) -> int:
    return day.year if day.month >= 4 else day.year - 1


def _named(start: int) -> str:
    return f"FY {start}-{(start + 1) % 100:02d}"
