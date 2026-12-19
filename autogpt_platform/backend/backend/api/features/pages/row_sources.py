"""Where a section's rows come from. Sections read through ``RowSource`` and
never the collection tables, so a connected source is one more implementation."""

from datetime import date
from typing import Protocol

from backend.data.collections.model import (
    Aggregate,
    Bucket,
    CollectionField,
    CollectionInfo,
    Condition,
    GroupValue,
    RowChange,
    RowPage,
    RowQuery,
)
from backend.data.collections.rule_model import PausedRule
from backend.data.db_accessors import collection_rules_db, collections_db


class RowSource(Protocol):
    id: str
    name: str
    fields: list[CollectionField]
    key_field: str | None
    # Whether the owner may edit, add and delete rows through a page.
    writable: bool
    recomputing: bool
    # Whether someone other than the owner named it: outside text to Otto.
    named_from_outside: bool

    async def query(self, user_id: str, query: RowQuery) -> RowPage: ...

    async def activity(self, user_id: str, limit: int) -> list[RowChange]: ...

    async def paused_rules(self, user_id: str) -> list[PausedRule]: ...

    async def aggregate(
        self,
        user_id: str,
        aggregates: list[Aggregate],
        conditions: list[Condition],
        today: date | None = None,
    ) -> list[float | None]: ...

    async def group(
        self,
        user_id: str,
        group_by: str,
        aggregate: Aggregate,
        *,
        bucket: Bucket | None,
        conditions: list[Condition],
        today: date | None = None,
    ) -> list[GroupValue]: ...


class CollectionRowSource:
    def __init__(self, info: CollectionInfo, organization_id: str):
        self.organization_id = organization_id
        self.id = info.id
        self.name = info.name
        self.fields = info.fields
        self.key_field = info.key_field
        self.writable = True
        self.recomputing = info.recomputing
        self.named_from_outside = info.named_from_outside

    async def query(self, user_id: str, query: RowQuery) -> RowPage:
        return await collections_db().query_rows(
            user_id, self.id, query, organization_id=self.organization_id
        )

    async def activity(self, user_id: str, limit: int) -> list[RowChange]:
        return await collections_db().collection_activity(
            user_id, self.id, limit, organization_id=self.organization_id
        )

    async def paused_rules(self, user_id: str) -> list[PausedRule]:
        return await collection_rules_db().paused_rules(user_id, self.id)

    async def aggregate(
        self,
        user_id: str,
        aggregates: list[Aggregate],
        conditions: list[Condition],
        today: date | None = None,
    ) -> list[float | None]:
        return await collections_db().aggregate_rows(
            user_id,
            self.id,
            aggregates,
            conditions,
            today,
            organization_id=self.organization_id,
        )

    async def group(
        self,
        user_id: str,
        group_by: str,
        aggregate: Aggregate,
        *,
        bucket: Bucket | None,
        conditions: list[Condition],
        today: date | None = None,
    ) -> list[GroupValue]:
        return await collections_db().group_rows(
            user_id,
            self.id,
            group_by,
            aggregate,
            bucket=bucket,
            conditions=conditions,
            today=today,
            organization_id=self.organization_id,
        )
