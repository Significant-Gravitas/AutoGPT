"""Skill owner keys in both of their forms, until a later release rewrites them.

An owner key is ``org:<organization>:<owner>``, the owner being an expert id or
``personal``. Rows written before organizations, and rows an older server
writes while this release rolls out, carry the owner alone and their
organization in ``organizationId`` (data step 1, then
``fill_skill_row_organization``, fill it). The rewrite in
``data_steps/20261219150000_data_step_3_owner_keys`` turns them into the full
form in a later release, once no older server reads them by the short form.

Until then a read matches both forms, a record carries the full form (what the
rewrite will make of its row), and a new row gets the full form. So code that
compares keys sees each row as the rewrite will leave it, and an older server
still finds the rows it wrote.
"""

from __future__ import annotations

import prisma.models
from prisma import Prisma

ORG_PREFIX = "org:"


def canonical_owner_key(owner_key: str, organization_id: str | None) -> str:
    """The full form of a row's key: what the rewrite will make of it."""
    if owner_key.startswith(ORG_PREFIX) or organization_id is None:
        return owner_key
    return f"{ORG_PREFIX}{organization_id}:{owner_key}"


def short_owner_key(owner_key: str) -> tuple[str, str | None]:
    """The short key and the organization a full key's older rows still carry;
    a short key is its own, with no organization."""
    if not owner_key.startswith(ORG_PREFIX):
        return owner_key, None
    organization_id, _, owner = owner_key[len(ORG_PREFIX) :].partition(":")
    if not organization_id or not owner:
        return owner_key, None
    return owner, organization_id


def canonical_owner_key_sql(alias: str = "") -> str:
    """SQL for a row's full key, as `canonical_owner_key` computes it."""
    column = f'{alias}."' if alias else '"'
    key, organization = f'{column}ownerKey"', f'{column}organizationId"'
    return (
        f"(CASE WHEN {key} LIKE '{ORG_PREFIX}%' OR {organization} IS NULL "
        f"THEN {key} ELSE '{ORG_PREFIX}' || {organization} || ':' || {key} END)"
    )


async def find_head_row(
    client: Prisma | None, user_id: str, owner_key: str, skill_name: str
) -> prisma.models.SkillHead | None:
    """The head of *skill_name* for *owner_key*, in either form.

    A head an older server made while a full-form one already stood (it could
    not see it) is a twin the rewrite merges; until then the full-form one is
    the head.
    """
    short, organization_id = short_owner_key(owner_key)
    rows = await prisma.models.SkillHead.prisma(client).find_many(
        where={
            "userId": user_id,
            "skillName": skill_name,
            "OR": [
                {"ownerKey": owner_key},
                {"ownerKey": short, "organizationId": organization_id},
            ],
        }
    )
    return next((row for row in rows if row.ownerKey == owner_key), None) or next(
        iter(rows), None
    )
