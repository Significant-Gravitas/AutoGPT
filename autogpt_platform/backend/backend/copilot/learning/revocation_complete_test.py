from unittest.mock import AsyncMock

import pytest

from . import contract, publish, publish_test, revocation
from .publish_test import (
    BODY_V1,
    BODY_V2,
    EXPERT,
    KIND,
    NAME,
    USER,
    _Adapter,
    _content,
    _seed,
)

workspace = publish_test.workspace


async def _seed_dependent(store):
    source = await store.upsert_source_revision(
        USER,
        expert_id=EXPERT,
        source_kind=KIND,
        source_id="withdrawn",
        revision="1",
        evidence_refs=[],
        outcome_signals=[],
    )
    current, independent = await _seed(store)
    store.versions[current.id] = current.model_copy(
        update={
            "sources": [{"source_id": source.id}],
            "base_version_id": independent.id,
        }
    )
    return source, current, independent


@pytest.mark.asyncio
async def test_revocation_finds_old_current_and_fallback_beyond_history_cap(
    fake_store, workspace
):
    source, current, independent = await _seed_dependent(fake_store)
    noisy = await fake_store.ensure_head(USER, None, "frequently-edited")
    for n in range(601):
        await fake_store.create_version(
            USER,
            head=noisy,
            content=f"Edit {n}",
            description="Noise",
            triggers=[],
            origin="edited",
        )
    affected = await revocation.invalidate_versions_for_source(
        USER, source, "withdrawn"
    )
    assert current.id in affected
    head = await fake_store.get_head(USER, EXPERT, NAME)
    restored = await fake_store.get_version(USER, head.current_version_id)
    assert restored.restored_from_version_id == independent.id
    assert restored.state == "ready" and head.use_paused_at is None
    assert (
        len(
            await fake_store.list_versions(
                USER, "personal", noisy.skill_name, limit=1000
            )
        )
        == 601
    )


@pytest.mark.asyncio
@pytest.mark.parametrize("owner_paused", [False, True])
async def test_retry_after_repair_exception_recovers_without_overriding_owner_pause(
    fake_store, workspace, monkeypatch, owner_paused
):
    source, current, independent = await _seed_dependent(fake_store)
    await fake_store.update_head_policy(USER, EXPERT, NAME, use_paused=owner_paused)
    original = revocation.restore_version
    broken = AsyncMock(side_effect=RuntimeError("temporary database outage"))
    monkeypatch.setattr(revocation, "restore_version", broken)
    with pytest.raises(RuntimeError, match="temporary database outage"):
        await revocation.invalidate_versions_for_source(USER, source, "withdrawn")
    assert (await fake_store.get_version(USER, current.id)).state == "invalidated"
    monkeypatch.setattr(revocation, "restore_version", original)
    assert current.id in await revocation.invalidate_versions_for_source(
        USER, source, "withdrawn"
    )
    head = await fake_store.get_head(USER, EXPERT, NAME)
    restored = await fake_store.get_version(USER, head.current_version_id)
    assert restored.restored_from_version_id == independent.id
    assert (head.use_paused_at is not None) == owner_paused
    await revocation.invalidate_versions_for_source(USER, source, "withdrawn")
    after = await fake_store.get_head(USER, EXPERT, NAME)
    assert after.current_version_id == restored.id
    assert (await fake_store.get_version(USER, restored.id)).state == "ready"


@pytest.mark.asyncio
@pytest.mark.parametrize("with_eligible_base", [True, False])
async def test_revocation_skips_ineligible_fallback_and_restores_or_pauses(
    fake_store, workspace, monkeypatch, with_eligible_base
):
    """When the newest ready fallback depends on an unavailable source,
    revocation either restores an older eligible version or pauses the skill."""
    from backend.data.skill_publication import VersionDraft

    monkeypatch.setitem(contract._ADAPTERS, KIND, _Adapter(fake_store))
    source_e = await fake_store.upsert_source_revision(
        USER,
        expert_id=EXPERT,
        source_kind=KIND,
        source_id="source-e",
        revision="1",
        evidence_refs=[],
        outcome_signals=[],
    )
    source_a = await fake_store.upsert_source_revision(
        USER,
        expert_id=EXPERT,
        source_kind=KIND,
        source_id="source-a",
        revision="1",
        evidence_refs=[],
        outcome_signals=[],
    )
    dep_e = publish.SourceSnapshot(
        source_id=source_e.id,
        source_kind=source_e.source_kind,
        source_ref=source_e.source_id,
        revision=source_e.revision,
        epoch=source_e.epoch,
    ).as_dependency()
    dep_a = publish.SourceSnapshot(
        source_id=source_a.id,
        source_kind=source_a.source_kind,
        source_ref=source_a.source_id,
        revision=source_a.revision,
        epoch=source_a.epoch,
    ).as_dependency()

    specs = (
        [
            (BODY_V1, "edited", []),
            (BODY_V2, "saved_overnight", [dep_e]),
            (BODY_V2, "saved_overnight", [dep_a]),
        ]
        if with_eligible_base
        else [
            (BODY_V1, "saved_overnight", [dep_e]),
            (BODY_V2, "saved_overnight", [dep_a]),
        ]
    )
    versions = []
    for body, origin, sources in specs:
        head = await fake_store.ensure_head(USER, EXPERT, NAME)
        committed = await fake_store.commit_version_safe(
            USER,
            head=head,
            expected_current_version=head.current_version,
            draft=VersionDraft(
                content=_content(body),
                description="Import a CSV",
                triggers=["csv"],
                origin=origin,
                base_version_id=head.current_version_id,
                sources=sources,
            ),
        )
        await fake_store.complete_publication(
            USER, version_id=committed.version.id, review_id=None
        )
        versions.append(committed.version)

    # Source E becomes inaccessible without invalidating V_E.
    fake_store.sources.pop(source_e.id)
    excluded_a = await fake_store.set_source_eligibility(
        USER, source_a.id, "excluded", excluded_by_user_id=USER
    )
    affected = await revocation.invalidate_versions_for_source(
        USER, excluded_a, "source excluded"
    )
    assert versions[-1].id in affected

    head = await fake_store.get_head(USER, EXPERT, NAME)
    assert head is not None
    if with_eligible_base:
        restored = await fake_store.get_version(USER, head.current_version_id)
        assert restored is not None
        assert restored.state == "ready"
        assert restored.restored_from_version_id == versions[0].id
        assert head.use_paused_at is None
    else:
        assert head.use_paused_at is not None


@pytest.mark.asyncio
async def test_revocation_pauses_when_all_restore_attempts_hit_stale_eligibility(
    fake_store, workspace, monkeypatch
):
    source, current, _ = await _seed_dependent(fake_store)
    calls: list[str] = []

    async def stale_restore(**kwargs):
        calls.append(kwargs["version_id"])
        return publish.PublishOutcome(
            status="stale_eligibility", reason="source became unavailable mid-restore"
        )

    monkeypatch.setattr(revocation, "restore_version", stale_restore)
    affected = await revocation.invalidate_versions_for_source(
        USER, source, "withdrawn"
    )
    assert current.id in affected
    assert len(calls) == 1
    head = await fake_store.get_head(USER, EXPERT, NAME)
    assert head is not None
    assert head.use_paused_at is not None


@pytest.mark.asyncio
@pytest.mark.parametrize("with_older_eligible", [True, False])
async def test_revocation_skips_blocked_content_and_tries_older_or_pauses(
    fake_store, workspace, monkeypatch, with_older_eligible
):
    from backend.data.skill_publication import VersionDraft

    source = await fake_store.upsert_source_revision(
        USER,
        expert_id=EXPERT,
        source_kind=KIND,
        source_id="withdrawn-blocked",
        revision="1",
        evidence_refs=[],
        outcome_signals=[],
    )
    dep = publish.SourceSnapshot(
        source_id=source.id,
        source_kind=source.source_kind,
        source_ref=source.source_id,
        revision=source.revision,
        epoch=source.epoch,
    ).as_dependency()

    specs = (
        [(BODY_V1, []), (BODY_V2, []), (BODY_V2, [dep])]
        if with_older_eligible
        else [(BODY_V1, []), (BODY_V2, [dep])]
    )
    versions = []
    for body, sources in specs:
        head = await fake_store.ensure_head(USER, EXPERT, NAME)
        committed = await fake_store.commit_version_safe(
            USER,
            head=head,
            expected_current_version=head.current_version,
            draft=VersionDraft(
                content=_content(body),
                description="Import a CSV",
                triggers=["csv"],
                origin="saved_overnight",
                base_version_id=head.current_version_id,
                sources=sources,
            ),
        )
        await fake_store.complete_publication(
            USER, version_id=committed.version.id, review_id=None
        )
        versions.append(committed.version)

    blocked_candidate = versions[-2].id
    real_restore = revocation.restore_version
    tried: list[str] = []

    async def restore_with_blocked(**kwargs):
        tried.append(kwargs["version_id"])
        if kwargs["version_id"] == blocked_candidate:
            return publish.PublishOutcome(
                status="blocked_content", reason="blocked content check"
            )
        return await real_restore(**kwargs)

    monkeypatch.setattr(revocation, "restore_version", restore_with_blocked)
    await revocation.invalidate_versions_for_source(USER, source, "withdrawn")
    head = await fake_store.get_head(USER, EXPERT, NAME)
    assert head is not None
    if with_older_eligible:
        assert tried == [versions[1].id, versions[0].id]
        restored = await fake_store.get_version(USER, head.current_version_id)
        assert restored is not None and restored.state == "ready"
        assert restored.restored_from_version_id == versions[0].id
        assert head.use_paused_at is None
    else:
        assert tried == [versions[0].id]
        assert head.use_paused_at is not None


@pytest.mark.asyncio
async def test_revocation_leaves_skill_unpaused_on_write_failed(
    fake_store, workspace, monkeypatch
):
    source, current, _ = await _seed_dependent(fake_store)

    async def write_failed_restore(**kwargs):
        return publish.PublishOutcome(
            status="write_failed", reason="temporary workspace lock"
        )

    monkeypatch.setattr(revocation, "restore_version", write_failed_restore)
    affected = await revocation.invalidate_versions_for_source(
        USER, source, "withdrawn"
    )
    assert current.id in affected
    head = await fake_store.get_head(USER, EXPERT, NAME)
    assert head is not None
    assert head.use_paused_at is None
