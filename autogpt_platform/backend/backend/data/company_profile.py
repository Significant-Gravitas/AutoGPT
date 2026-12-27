"""What a company says about itself, for Otto and every expert its people chat
with: the "About" text in its organization settings, kept in
``Organization.description``. How a chat gets it is in
``backend.copilot.company_context``."""

import prisma.types
from prisma import Prisma
from prisma.models import AuditLog, Organization
from pydantic import BaseModel

from backend.util.json import SafeJson


class CompanyProfile(BaseModel):
    name: str
    about: str


async def get_company_profile(
    organization_id: str, user_id: str
) -> CompanyProfile | None:
    """What *organization_id* says about itself, read live, for *user_id*, an
    active member. None for a company that wrote nothing, a personal or deleted
    organization, and anyone who isn't a member."""
    org = await Organization.prisma().find_first(
        where={
            "id": organization_id,
            "isPersonal": False,
            "deletedAt": None,
            "Members": {"some": {"userId": user_id, "status": "ACTIVE"}},
        }
    )
    about = as_company_text(org.description) if org else None
    if org is None or about is None:
        return None
    return CompanyProfile(name=org.name, about=about)


def as_company_text(typed: str | None) -> str | None:
    """*typed* as it is kept: without the space around it, and None when
    nothing is left."""
    return (typed or "").strip() or None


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
    await log_company_text(tx, organization_id, admin_id, None, about)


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
        "action": "ORGANIZATION_ABOUT_CHANGED",
        "beforeJson": SafeJson({"characters": len(before or "")}),
        "afterJson": SafeJson({"characters": len(after or "")}),
    }
    await AuditLog.prisma(tx).create(data=data)
