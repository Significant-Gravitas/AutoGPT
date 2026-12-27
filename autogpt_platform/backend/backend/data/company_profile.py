"""What a company says about itself, for Otto and every expert its people chat
with: the "About" text in its organization settings, kept in
``Organization.description``. How a chat gets it is in
``backend.copilot.company_context``."""

from datetime import datetime
from typing import Annotated

import prisma.types
from prisma import Prisma
from prisma.models import AuditLog, Organization
from pydantic import AfterValidator, BaseModel, Field

from backend.util.invisible_characters import as_shown
from backend.util.json import SafeJson
from backend.util.text_limits import MAX_DESCRIPTION_LENGTH

_CHANGED_ACTION = "ORGANIZATION_ABOUT_CHANGED"


class CompanyProfile(BaseModel):
    name: str
    about: str
    # Whether the text was written, changed or taken out after the time asked
    # about. Only then can ``about`` be empty.
    changed: bool = False


async def get_company_profile(
    organization_id: str, user_id: str, since: datetime | None = None
) -> CompanyProfile | None:
    """What *organization_id* says about itself, read live, for *user_id*, an
    active member, and whether that changed after *since*. None for a company
    that says nothing and didn't since then, a personal or deleted organization,
    and anyone who isn't a member."""
    # Before the text: a change in between shows the new one at worst.
    changed = since is not None and await _changed_after(organization_id, since)
    org = await Organization.prisma().find_first(
        where={
            "id": organization_id,
            "isPersonal": False,
            "deletedAt": None,
            "Members": {"some": {"userId": user_id, "status": "ACTIVE"}},
        }
    )
    if org is None:
        return None
    about = as_company_text(org.description)
    if about is None and not changed:
        return None
    return CompanyProfile(name=org.name, about=about or "", changed=changed)


async def _changed_after(organization_id: str, since: datetime) -> bool:
    """Every write of the text leaves a row (:func:`log_company_text`)."""
    row = await AuditLog.prisma().find_first(
        where={
            "organizationId": organization_id,
            "createdAt": {"gt": since},
            "action": _CHANGED_ACTION,
        }
    )
    return row is not None


def as_company_text(typed: str | None, *, for_model: bool = False) -> str | None:
    """*typed* as it is kept and people read it (:func:`as_shown`), line by
    line, without the space around it. A model gets it without the joiners,
    which only matter to how it looks. None when nothing of it shows."""
    lines = (typed or "").replace("\t", " ").splitlines()
    text = "\n".join(as_shown(line, keep_joiners=not for_model) for line in lines)
    return text.strip() if as_shown(text).strip() else None


def _checked(typed: str | None) -> str | None:
    if typed is None:
        return None
    about = as_company_text(typed) or ""
    # One character can become several, as a ligature does.
    if len(about) > MAX_DESCRIPTION_LENGTH:
        raise ValueError(f"Must be {MAX_DESCRIPTION_LENGTH:,} characters or less")
    return about


# A text somebody sends, as it will be kept; "" says it is meant to be empty.
CompanyText = Annotated[
    str | None, Field(max_length=MAX_DESCRIPTION_LENGTH), AfterValidator(_checked)
]


async def fill_company_text(
    tx: Prisma, organization_id: str, about: str | None, admin_id: str
) -> None:
    """Give the organization the text AutoGPT's staff, *admin_id*, wrote for it,
    unless it has one: what its own people wrote stays."""
    org = await Organization.prisma(tx).find_unique_or_raise(
        where={"id": organization_id}
    )
    if about is None or as_company_text(org.description) is not None:
        return
    await Organization.prisma(tx).update(
        where={"id": organization_id}, data={"description": about}
    )
    await log_company_text(tx, organization_id, admin_id, org.description, about)


async def log_company_text(
    tx: Prisma,
    organization_id: str,
    actor_user_id: str,
    before: str | None,
    after: str | None,
) -> None:
    """Record who changed the text, if it did change. Its length only: a text
    an admin took out isn't kept here."""
    if before == after:
        return
    data: prisma.types.AuditLogCreateInput = {
        "organizationId": organization_id,
        "actorUserId": actor_user_id,
        "entityType": "Organization",
        "entityId": organization_id,
        "action": _CHANGED_ACTION,
        "beforeJson": SafeJson({"characters": len(before or "")}),
        "afterJson": SafeJson({"characters": len(after or "")}),
    }
    await AuditLog.prisma(tx).create(data=data)
