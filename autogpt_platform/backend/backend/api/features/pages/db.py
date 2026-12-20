"""Stored pages: the user's own, each with the design it replaced and a revision."""

from datetime import datetime
from typing import Any

from prisma.models import LibraryAgent, Page
from pydantic import BaseModel

from backend.data.db import query_raw_with_schema, transaction
from backend.util.exceptions import NotFoundError
from backend.util.json import SafeJson

# Documented in docs/platform/rate-limits.md: update it with any change here.
MAX_PAGES_PER_USER = 50
MAX_SUGGESTED_WORKFLOWS = 5


class StaleRevisionError(ValueError):
    """The page changed after the version a save was based on."""


class PageRecord(BaseModel):
    id: str
    title: str
    design: dict[str, Any]
    previous_design: dict[str, Any] | None = None
    revision: int
    pinned_library_agent_id: str | None = None
    chat_session_id: str | None = None
    updated_at: datetime
    organization_id: str
    team_id: str | None = None


async def list_pages(user_id: str, *, organization_id: str) -> list[PageRecord]:
    rows = await Page.prisma().find_many(
        where={"userId": user_id, "organizationId": organization_id},
        order={"updatedAt": "desc"},
        take=MAX_PAGES_PER_USER,
    )
    return [_record(row) for row in rows]


async def get_page(
    user_id: str, page_id: str, *, organization_id: str
) -> PageRecord | None:
    row = await Page.prisma().find_first(
        where={"id": page_id, "userId": user_id, "organizationId": organization_id}
    )
    return _record(row) if row else None


class RepeatedWorkflow(BaseModel):
    library_agent_id: str
    name: str
    reads: int
    runs: int


async def repeated_workflows(
    user_id: str, since: datetime, at_least: int, *, organization_id: str
) -> list[RepeatedWorkflow]:
    """The user's workflows read or run *at_least* times since *since* that no page shows."""
    rows = await query_raw_with_schema(
        _REPEATED_WORKFLOWS, user_id, since.isoformat(), at_least
    )
    shown = {
        ref
        for page in await list_pages(user_id, organization_id=organization_id)
        for ref in _page_workflows(page)
    }
    # Capped after the filter: five shown workflows must not hide a sixth that isn't.
    return [
        RepeatedWorkflow.model_validate(row)
        for row in rows
        if row["library_agent_id"] not in shown
    ][:MAX_SUGGESTED_WORKFLOWS]


# Reads come from view_agent_output's READ events; runs are the ones a person or
# Otto started, not schedules or webhooks. One library entry per workflow.
_REPEATED_WORKFLOWS = """
WITH library AS (
    SELECT DISTINCT ON ("agentGraphId") "id", "agentGraphId", "agentGraphVersion", "name"
    FROM {schema_prefix}"LibraryAgent"
    WHERE "userId" = $1 AND NOT "isDeleted" AND NOT "isArchived"
    ORDER BY "agentGraphId", "updatedAt" DESC
), uses AS (
    SELECT "objectId" AS library_agent_id, 1 AS reads, 0 AS runs
    FROM {schema_prefix}"ActivityEvent"
    WHERE "userId" = $1 AND "category" = 'READ' AND "createdAt" >= $2::timestamptz
    UNION ALL
    SELECT library."id", 0, 1
    FROM {schema_prefix}"AgentGraphExecution" e
    JOIN library ON library."agentGraphId" = e."agentGraphId"
    WHERE e."userId" = $1 AND NOT e."isDeleted" AND e."createdAt" >= $2::timestamptz
      AND e."triggerSource" IN ('copilot', 'manual')
)
SELECT uses.library_agent_id, COALESCE(library."name", g."name") AS name,
       SUM(uses.reads)::int AS reads, SUM(uses.runs)::int AS runs
FROM uses
JOIN library ON library."id" = uses.library_agent_id
JOIN {schema_prefix}"AgentGraph" g
  ON g."id" = library."agentGraphId" AND g."version" = library."agentGraphVersion"
GROUP BY uses.library_agent_id, library."name", g."name"
HAVING SUM(uses.reads) + SUM(uses.runs) >= $3
ORDER BY SUM(uses.reads) + SUM(uses.runs) DESC
"""


def _page_workflows(page: PageRecord) -> set[str]:
    refs = {page.pinned_library_agent_id} if page.pinned_library_agent_id else set()
    return refs | set(_workflow_refs(page.design))


def _workflow_refs(value: Any) -> list[str]:
    # Every section and card kind names its workflow under "workflow".
    if isinstance(value, dict):
        own = [value["workflow"]] if isinstance(value.get("workflow"), str) else []
        return own + [ref for item in value.values() for ref in _workflow_refs(item)]
    if isinstance(value, list):
        return [ref for item in value for ref in _workflow_refs(item)]
    return []


async def get_pinned_page(
    user_id: str, library_agent_id: str, *, organization_id: str
) -> PageRecord | None:
    row = await Page.prisma().find_first(
        where={
            "pinnedLibraryAgentId": library_agent_id,
            "userId": user_id,
            "organizationId": organization_id,
        }
    )
    return _record(row) if row else None


async def create_page(
    user_id: str,
    title: str,
    design: dict[str, Any],
    *,
    organization_id: str,
    team_id: str | None = None,
    chat_session_id: str | None = None,
) -> PageRecord:
    if await Page.prisma().count(where={"userId": user_id}) >= MAX_PAGES_PER_USER:
        raise ValueError(
            f"You have the most pages one account can keep ({MAX_PAGES_PER_USER})"
        )
    row = await Page.prisma().create(
        data={
            "userId": user_id,
            "organizationId": organization_id,
            "teamId": team_id,
            "title": title,
            "design": SafeJson(design),
            **({"chatSessionId": chat_session_id} if chat_session_id else {}),
        }
    )
    return _record(row)


async def save_page_design(
    user_id: str,
    page_id: str,
    title: str,
    design: dict[str, Any],
    *,
    based_on: int,
    organization_id: str,
) -> PageRecord:
    """Store *design* over revision *based_on*, keeping the one it replaces."""
    current = await get_page(user_id, page_id, organization_id=organization_id)
    if current is None:
        raise NotFoundError(f"Page #{page_id} not found")
    # The design kept as the previous one must be revision based_on's, not an older read.
    if current.revision != based_on:
        raise StaleRevisionError(
            f"This page changed since revision {based_on}; it is at revision {current.revision} now"
        )
    async with transaction() as tx:
        updated = await Page.prisma(tx).update_many(
            where={
                "id": page_id,
                "userId": user_id,
                "organizationId": organization_id,
                "revision": based_on,
            },
            data={
                "title": title,
                "design": SafeJson(design),
                "previousDesign": SafeJson(current.design),
                "revision": {"increment": 1},
            },
        )
        # The update locks the row until commit, so this reads the revision it wrote.
        row = (
            await Page.prisma(tx).find_first(
                where={
                    "id": page_id,
                    "userId": user_id,
                    "organizationId": organization_id,
                }
            )
            if updated
            else None
        )
    if row is None:
        raise StaleRevisionError(f"This page changed since revision {based_on}")
    return _record(row)


async def restore_previous(
    user_id: str, page_id: str, *, organization_id: str
) -> PageRecord:
    """Swap the design and the one before it, so a restore can be undone."""
    current = await get_page(user_id, page_id, organization_id=organization_id)
    if current is None:
        raise NotFoundError(f"Page #{page_id} not found")
    if current.previous_design is None:
        raise ValueError("This page has no earlier version to restore")
    return await save_page_design(
        user_id,
        page_id,
        str(current.previous_design.get("title") or current.title),
        current.previous_design,
        based_on=current.revision,
        organization_id=organization_id,
    )


async def set_page_pin(
    user_id: str, page_id: str, library_agent_id: str | None, *, organization_id: str
) -> PageRecord:
    """Pin the page to the user's workflow, moving the pin off any other page,
    or unpin it with None."""
    async with transaction() as tx:
        page = await Page.prisma(tx).find_first(
            where={"id": page_id, "userId": user_id, "organizationId": organization_id}
        )
        if page is None:
            raise NotFoundError(f"Page #{page_id} not found")
        if library_agent_id is not None:
            owned = await LibraryAgent.prisma(tx).find_first(
                where={"id": library_agent_id, "userId": user_id, "isDeleted": False}
            )
            if owned is None:
                raise NotFoundError(f"Library agent #{library_agent_id} not found")
            await Page.prisma(tx).update_many(
                where={"pinnedLibraryAgentId": library_agent_id, "userId": user_id},
                data={"pinnedLibraryAgentId": None},
            )
        row = await Page.prisma(tx).update(
            where={"id": page_id}, data={"pinnedLibraryAgentId": library_agent_id}
        )
    assert row is not None
    return _record(row)


async def delete_page(user_id: str, page_id: str, *, organization_id: str) -> bool:
    deleted = await Page.prisma().delete_many(
        where={"id": page_id, "userId": user_id, "organizationId": organization_id}
    )
    return deleted > 0


def _record(row: Page) -> PageRecord:
    return PageRecord(
        id=row.id,
        title=row.title,
        design=_as_dict(row.design),
        previous_design=_as_dict(row.previousDesign) if row.previousDesign else None,
        revision=row.revision,
        pinned_library_agent_id=row.pinnedLibraryAgentId,
        chat_session_id=row.chatSessionId,
        updated_at=row.updatedAt,
        organization_id=row.organizationId,
        team_id=row.teamId,
    )


def _as_dict(value: Any) -> dict[str, Any]:
    return value if isinstance(value, dict) else {}
