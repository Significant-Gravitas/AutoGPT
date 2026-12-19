"""What happens to a member's pages and collections when they leave an
organization: they stay in it, and go to its owner."""

import logging
from typing import Any

from prisma.models import Collection

from backend.data.db import execute_raw_with_schema

from .fields import name_key
from .model import MAX_NAME_CHARS

logger = logging.getLogger(__name__)

LEFT_RULE = "Its creator left the organization; set it again with one of your workflows"

# Tables whose rows copy their collection's owner, found by the collection.
_BY_COLLECTION = (
    "CollectionRow",
    "CollectionRowNote",
    "CollectionRowChange",
    "CollectionDeletedRow",
)


async def hand_over(
    tx: Any, organization_id: str, leaver_id: str, owner_id: str
) -> None:
    """Give the organization's owner every page and collection *leaver_id* made
    in it. A collection whose name the owner already uses there is renamed;
    the leaver's rules on it are paused, since they ran the leaver's workflows."""
    collections = await Collection.prisma(tx).find_many(
        where={"organizationId": organization_id, "userId": leaver_id},
        order={"createdAt": "asc"},
    )
    for collection in collections:
        name = await _free_name(tx, organization_id, owner_id, collection.name)
        await Collection.prisma(tx).update(
            where={"id": collection.id},
            data={"userId": owner_id, "name": name, "nameKey": name_key(name)},
        )
    ids = [c.id for c in collections]
    if ids:
        await _move_children(tx, ids, owner_id)
    # The pin and the chat were the leaver's own, so they don't come along.
    pages = await execute_raw_with_schema(
        'UPDATE {schema_prefix}"Page" SET "userId" = $1, '
        '"pinnedLibraryAgentId" = NULL, "chatSessionId" = NULL '
        'WHERE "organizationId" = $2 AND "userId" = $3',
        owner_id,
        organization_id,
        leaver_id,
        client=tx,
    )
    logger.info(
        f"Handed {pages} pages and {len(ids)} collections of user {leaver_id} "
        f"in org {organization_id} to {owner_id}"
    )


async def _move_children(tx: Any, ids: list[str], owner_id: str) -> None:
    for table in _BY_COLLECTION:
        await execute_raw_with_schema(
            f'UPDATE {{schema_prefix}}"{table}" SET "userId" = $1 '
            'WHERE "collectionId" = ANY($2::text[])',
            owner_id,
            ids,
            client=tx,
        )
    await execute_raw_with_schema(
        'UPDATE {schema_prefix}"CollectionRowLink" l SET "userId" = $1 '
        'FROM {schema_prefix}"CollectionRow" r '
        'WHERE r."id" = l."fromRowId" AND r."collectionId" = ANY($2::text[])',
        owner_id,
        ids,
        client=tx,
    )
    await execute_raw_with_schema(
        'UPDATE {schema_prefix}"CollectionRuleFire" f SET "userId" = $1 '
        'FROM {schema_prefix}"CollectionRule" r '
        'WHERE r."id" = f."ruleId" AND r."collectionId" = ANY($2::text[])',
        owner_id,
        ids,
        client=tx,
    )
    await execute_raw_with_schema(
        'UPDATE {schema_prefix}"CollectionRule" SET "userId" = $1, '
        '"pausedReason" = $3 WHERE "collectionId" = ANY($2::text[])',
        owner_id,
        ids,
        LEFT_RULE,
        client=tx,
    )


async def _free_name(tx: Any, organization_id: str, owner_id: str, name: str) -> str:
    candidate, n = name, 1
    while await Collection.prisma(tx).count(
        where={
            "organizationId": organization_id,
            "userId": owner_id,
            "nameKey": name_key(candidate),
        }
    ):
        n += 1
        suffix = f" ({n})"
        candidate = name[: MAX_NAME_CHARS - len(suffix)].rstrip() + suffix
    return candidate
