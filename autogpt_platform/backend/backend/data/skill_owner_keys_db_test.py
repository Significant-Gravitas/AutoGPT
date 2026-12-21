"""Learned skills an older server wrote keep their owner key's short form
("personal" or an expert's id) until release D rewrites it (migrations
20261222120100_skill_owner_keys_merge and 20261222120101_skill_owner_keys_rewrite).
The code reads them under the full key (backend/data/skill_owner_keys.py):
they stay visible and usable, the chat's next turn keeps its source learnable
and adds no second head, and the rewrite then leaves one row of each kind in
the full form, even where both forms stood, with nothing learned lost."""

from __future__ import annotations

from datetime import UTC, datetime, timedelta
from uuid import uuid4

import pytest
from prisma import Prisma
from prisma.models import SkillHead, SkillSuppression, SkillUseEvent, SkillVersion

from backend.api.features.orgs.db import get_user_default_team
from backend.copilot.learning.retrieval import resolve_current_version
from backend.data import skill_learning as learning
from backend.data import skill_use as use
from backend.data import skill_versions as versions
from backend.data.db import prisma
from backend.data.skill_learning import canonical_revision, owner_key_for
from backend.util.test import SpinTestServer
from backend.util.testing import migration_sql, sql_statements, without_commits

NAME = "weekly-report"
CONTENT = "---\nname: weekly-report\n---\nCollect the numbers, then write it up.\n"
MERGE = "20261222120100_skill_owner_keys_merge"
REWRITE = "20261222120101_skill_owner_keys_rewrite"


class _Rollback(Exception):
    pass


async def _user_in_their_organization() -> tuple[str, str, str]:
    user_id = str(uuid4())
    await prisma.user.create(
        data={"id": user_id, "email": f"{user_id}@example.invalid", "name": "S"}
    )
    organization_id, team_id = await get_user_default_team(user_id)
    assert organization_id is not None and team_id is not None
    return user_id, organization_id, team_id


async def _older_servers_skill(user_id: str, chat_id: str) -> tuple[str, str]:
    """A skill as an older server writes it: the owner key alone and no
    organization, which the fill trigger gives it."""
    head = await SkillHead.prisma().create(
        data={"userId": user_id, "ownerKey": "personal", "skillName": NAME}
    )
    version = await SkillVersion.prisma().create(
        data={
            "userId": user_id,
            "ownerKey": "personal",
            "skillName": NAME,
            "headId": head.id,
            "version": 1,
            "content": CONTENT,
            "contentHash": versions.content_hash(CONTENT),
            "description": "The weekly report",
            "origin": "saved_overnight",
        }
    )
    await SkillHead.prisma().update(
        where={"id": head.id},
        data={
            "currentVersion": 1,
            "currentVersionId": version.id,
            "contentHash": versions.content_hash(CONTENT),
        },
    )
    await prisma.skilllearningsource.create(
        data={
            "userId": user_id,
            "ownerKey": "personal",
            "sourceKind": "chat_session",
            "sourceId": chat_id,
            "revision": canonical_revision("1"),
        }
    )
    await SkillUseEvent.prisma().create(
        data={
            "userId": user_id,
            "ownerKey": "personal",
            "skillName": NAME,
            "versionId": version.id,
            "kind": "loaded",
        }
    )
    await SkillSuppression.prisma().create(
        data={
            "userId": user_id,
            "ownerKey": "personal",
            "skillName": NAME,
            "behaviorFingerprint": "removed-step",
        }
    )
    return head.id, version.id


@pytest.mark.asyncio(loop_scope="session")
async def test_an_older_servers_skill_stays_visible_and_learnable(
    server: SpinTestServer,
):
    user_id, organization_id, team_id = await _user_in_their_organization()
    try:
        chat = await prisma.chatsession.create(
            data={
                "userId": user_id,
                "organizationId": organization_id,
                "teamId": team_id,
            }
        )
        head_id, version_id = await _older_servers_skill(user_id, chat.id)
        owner_key = owner_key_for(None, organization_id)

        # Usable: what a chat loads, and what the skill's page lists.
        found = await resolve_current_version(
            user_id, None, NAME, organization_id=organization_id
        )
        assert found is not None
        head, version = found
        assert (head.id, head.owner_key) == (head_id, owner_key)
        assert version is not None and version.id == version_id
        assert [
            v.id for v in await versions.list_versions(user_id, owner_key, NAME)
        ] == [version_id]
        assert [
            h.skill_name for h in await versions.list_heads(user_id, owner_key)
        ] == [NAME]
        events = await use.list_use_events(user_id, owner_key, NAME)
        assert [e.version_id for e in events] == [version_id]
        assert [
            s.behavior_fingerprint
            for s in await use.list_suppressions(user_id, owner_key, NAME)
        ] == ["removed-step"]

        # The chat's next turn: the source stays learnable, under the full key.
        turn = await learning.upsert_source_revision(
            user_id,
            expert_id=None,
            organization_id=organization_id,
            source_kind="chat_session",
            source_id=chat.id,
            revision="2",
            evidence_refs=[{"kind": "tool", "ref": "msg:2"}],
            outcome_signals=[],
        )
        assert turn.eligibility == "eligible"
        assert (turn.owner_key, turn.revision) == (owner_key, canonical_revision("2"))
        assert await learning.list_pending_owner_keys(user_id) == [owner_key]
        pending = await learning.list_pending_sources(user_id, owner_key=owner_key)
        assert [s.id for s in pending] == [turn.id]

        # Learning from it lands on the same head, and nothing is suppressed twice.
        assert (
            await versions.ensure_head(
                user_id, None, NAME, organization_id=organization_id
            )
        ).id == head_id
        again = await use.add_suppression(
            user_id,
            expert_id=None,
            skill_name=NAME,
            behavior_fingerprint="removed-step",
            behavior_tokens=[],
            evidence_fingerprints=[],
            actor_user_id=user_id,
            reason="removed again",
            organization_id=organization_id,
        )
        assert again.reason == ""
        assert await SkillHead.prisma().count(where={"userId": user_id}) == 1
        assert await SkillSuppression.prisma().count(where={"userId": user_id}) == 1
    finally:
        await prisma.user.delete_many(where={"id": user_id})


@pytest.mark.asyncio(loop_scope="session")
async def test_the_rewrite_leaves_one_skill_in_the_full_form(server: SpinTestServer):
    """An older server made a short-form head while a full-form one stood: the
    rewrite merges them, keeps every version in the order they were made, and
    can run again."""
    user_id, organization_id, _ = await _user_in_their_organization()
    owner_key = owner_key_for(None, organization_id)
    start = datetime.now(UTC) - timedelta(hours=1)
    try:
        with pytest.raises(_Rollback):
            async with prisma.tx(timeout=timedelta(seconds=60)) as tx:
                full = await tx.skillhead.create(
                    data={
                        "userId": user_id,
                        "organizationId": organization_id,
                        "ownerKey": owner_key,
                        "skillName": NAME,
                    }
                )
                short = await tx.skillhead.create(
                    data={"userId": user_id, "ownerKey": "personal", "skillName": NAME}
                )
                made: list[str] = []
                for minute, (head, key, number) in enumerate(
                    [
                        (full, owner_key, 1),
                        (short, "personal", 1),
                        (full, owner_key, 2),
                        (short, "personal", 2),
                    ]
                ):
                    row = await tx.skillversion.create(
                        data={
                            "createdAt": start + timedelta(minutes=minute),
                            "userId": user_id,
                            "ownerKey": key,
                            "skillName": NAME,
                            "headId": head.id,
                            "version": number,
                            "content": f"{CONTENT}{minute}",
                            "contentHash": versions.content_hash(f"{CONTENT}{minute}"),
                            "description": "The weekly report",
                            "origin": "saved_overnight",
                        }
                    )
                    made.append(row.id)
                await tx.skillhead.update(
                    where={"id": full.id},
                    data={
                        "currentVersion": 2,
                        "currentVersionId": made[2],
                        "updatedAt": start + timedelta(minutes=5),
                    },
                )
                # The short head changed last, so it names the current version.
                await tx.skillhead.update(
                    where={"id": short.id},
                    data={
                        "currentVersion": 2,
                        "currentVersionId": made[3],
                        "usePausedAt": start,
                        "updatedAt": start + timedelta(minutes=10),
                    },
                )
                await tx.skilluseevent.create(
                    data={
                        "userId": user_id,
                        "ownerKey": "personal",
                        "skillName": NAME,
                        "versionId": made[1],
                        "kind": "loaded",
                    }
                )
                for key, evidence in ((owner_key, "a"), ("personal", "b")):
                    await tx.skillsuppression.create(
                        data={
                            "userId": user_id,
                            "ownerKey": key,
                            "skillName": NAME,
                            "behaviorFingerprint": "removed-step",
                            "behaviorTokens": [f"token-{evidence}"],
                            "evidenceFingerprints": [evidence],
                        }
                    )
                for key, chat in ((owner_key, "chat-full"), ("personal", "chat-short")):
                    source = await tx.skilllearningsource.create(
                        data={
                            "userId": user_id,
                            "ownerKey": key,
                            "sourceKind": "chat_session",
                            "sourceId": f"{chat}-{user_id}",
                            "revision": canonical_revision("1"),
                        }
                    )
                    await tx.skilllearningreview.create(
                        data={
                            "userId": user_id,
                            "ownerKey": key,
                            "sourceId": source.id,
                            "sourceRevision": canonical_revision("1"),
                            "policyVersion": 1,
                            "runId": str(uuid4()),
                            "disposition": "applied",
                            "skillName": NAME,
                            "appliedVersionId": made[3],
                        }
                    )
                learned_before = await _learned(tx, user_id)

                for _ in range(2):
                    for statement in sql_statements(migration_sql(MERGE)):
                        await tx.execute_raw(statement)
                    await tx.execute_raw(without_commits(migration_sql(REWRITE)))

                # Nothing learned is lost: every version, source, review and
                # use event stays, the twin head and suppression become one.
                assert await _learned(tx, user_id) == {
                    **learned_before,
                    "SkillHead": 1,
                    "SkillSuppression": 1,
                }
                assert {
                    (row["table"], row["key"])
                    for row in await tx.query_raw(_KEYS, user_id)
                } == {(table, owner_key) for table in learned_before}

                heads = await tx.skillhead.find_many(where={"userId": user_id})
                assert [(h.id, h.ownerKey) for h in heads] == [(full.id, owner_key)]
                assert heads[0].currentVersionId == made[3]
                assert heads[0].currentVersion == 4
                assert heads[0].usePausedAt is not None
                merged = await tx.skillversion.find_many(
                    where={"userId": user_id}, order={"version": "asc"}
                )
                assert [(v.id, v.version, v.headId, v.ownerKey) for v in merged] == [
                    (made[i], i + 1, full.id, owner_key) for i in range(4)
                ]
                event = await tx.skilluseevent.find_first_or_raise(
                    where={"userId": user_id}
                )
                assert (event.ownerKey, event.versionId) == (owner_key, made[1])
                suppressions = await tx.skillsuppression.find_many(
                    where={"userId": user_id}
                )
                assert [
                    (
                        s.ownerKey,
                        sorted(s.evidenceFingerprints),
                        sorted(s.behaviorTokens),
                    )
                    for s in suppressions
                ] == [(owner_key, ["a", "b"], ["token-a", "token-b"])]
                raise _Rollback
    finally:
        await prisma.user.delete_many(where={"id": user_id})


_TABLES = (
    "SkillHead",
    "SkillVersion",
    "SkillLearningSource",
    "SkillLearningReview",
    "SkillSuppression",
    "SkillUseEvent",
)
_KEYS = " UNION ".join(
    f'SELECT \'{table}\' AS "table", "ownerKey" AS "key" FROM "{table}" '
    'WHERE "userId" = $1'
    for table in _TABLES
)


async def _learned(tx: Prisma, user_id: str) -> dict[str, int]:
    """How many rows of each learned-skill table *user_id* has."""
    rows = await tx.query_raw(
        " UNION ALL ".join(
            f'SELECT \'{table}\' AS "table", COUNT(*)::int AS n FROM "{table}" '
            'WHERE "userId" = $1'
            for table in _TABLES
        ),
        user_id,
    )
    return {row["table"]: row["n"] for row in rows}
