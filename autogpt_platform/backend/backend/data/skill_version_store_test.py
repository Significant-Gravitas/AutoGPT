"""The per-user skill file store and version retention, against real Postgres."""

import asyncio
import json
import logging
from uuid import uuid4

import pytest

from backend.copilot.learning.owner_actions import restore_version
from backend.data import skill_publication as publication
from backend.data import skill_version_store as store
from backend.data import skill_versions as versions
from backend.data.account_erasure import org_segment
from backend.data.db import execute_raw_with_schema, query_raw_with_schema, transaction
from backend.data.skill_learning_test import (
    _cleanup,
    _create_user,
    _owner_key,
    _personal_tenancy,
    _source,
)
from backend.data.skill_package import file_sha256
from backend.data.skill_publication import ReviewStamp, VersionDraft
from backend.data.skill_version_files import SkillVersionFile, parse_version_files

SCRIPT = SkillVersionFile.from_content("scripts/check.py", b"print('same')")


async def _held(user: str) -> set[str]:
    rows = await query_raw_with_schema(
        'SELECT "sha256" FROM {schema_prefix}"SkillFileContent" WHERE "userId" = $1',
        user,
    )
    return {row["sha256"] for row in rows}


def _file(path: str, text: str) -> SkillVersionFile:
    return SkillVersionFile.from_content(path, text.encode())


def _sha(file: SkillVersionFile) -> str:
    return file_sha256(file.content)


@pytest.mark.asyncio(loop_scope="session")
async def test_a_file_unchanged_across_versions_skills_and_paths_is_stored_once(
    server,
):
    user = str(uuid4())
    await _create_user(user)
    try:
        first = await _save(user, [SCRIPT])
        second = await _save(user, [SCRIPT, _file("notes.md", "new")])
        moved = SkillVersionFile.from_content(
            "bin/check.py", SCRIPT.content, is_executable=True
        )
        other = await _save(user, [moved], name="other-skill")
        empty = await _save(user, [])
        plain = await _save(user, None)

        assert await _held(user) == {_sha(SCRIPT), _sha(_file("notes.md", "new"))}
        for version in (first, second, other, empty, plain):
            stored = await versions.get_version(user, version.id)
            assert stored is not None and stored.files == version.files
    finally:
        await _cleanup(user)


@pytest.mark.asyncio(loop_scope="session")
async def test_a_version_summary_is_its_owners_row_without_the_package(server):
    user, other = str(uuid4()), str(uuid4())
    await _create_user(user)
    await _create_user(other)
    try:
        first = await _save(user, [SCRIPT])
        await _save(user, [_file("notes.md", "new")])

        summary = await versions.get_version_summary(user, first.id)

        assert first.files
        assert summary == first.model_copy(update={"files": None})
        assert await versions.get_version_summary(other, first.id) is None
    finally:
        await _cleanup(user, other)


@pytest.mark.asyncio(loop_scope="session")
@pytest.mark.parametrize("other_user_holds_it", [False, True])
async def test_another_users_copy_of_a_file_changes_nothing_for_this_user(
    server, other_user_holds_it
):
    other, user = str(uuid4()), str(uuid4())
    await _create_user(other)
    await _create_user(user)
    try:
        if other_user_holds_it:
            await _save(other, [SCRIPT])
        async with transaction() as tx:
            package = await store.store_version_files(tx, user, [SCRIPT])

        assert package.stored == 1
        assert await _held(user) == {_sha(SCRIPT)}
        assert await _held(other) == ({_sha(SCRIPT)} if other_user_holds_it else set())
    finally:
        await _cleanup(other, user)


@pytest.mark.asyncio(loop_scope="session")
async def test_history_keeps_the_newest_versions_and_what_open_work_points_at(
    server, mocker
):
    mocker.patch.object(store, "MAX_VERSIONS_PER_SKILL", 3)
    user, other = str(uuid4()), str(uuid4())
    await _create_user(user)
    await _create_user(other)
    a, b, c, d = (_file(f"{n}.md", n) for n in "abcd")
    try:
        others = await _save(other, [d])
        v1 = await _save(user, [a])
        await _save(user, [], state="needs_decision", base_version_id=v1.id)
        v3 = await _save(user, [b])
        head = await versions.ensure_head(user, None, "store-check")
        assert await versions.publish_version_if_current(
            user,
            head.id,
            expected_current_version=0,
            version_id=v3.id,
            version_number=v3.version,
            new_content_hash=v3.content_hash,
        )
        v4 = await _save(user, [c])
        await _save(user, [d])
        await _save(user, [a])
        await _save(user, [a], restored_from_version_id=v4.id)
        await _save(user, [a])

        listed = await versions.list_versions(
            user, await _owner_key(user), "store-check"
        )
        whole = {v.version for v in listed if v.state != store.PRUNED_STATE}
        pruned = [v for v in listed if v.state == store.PRUNED_STATE]

        assert sorted(v.version for v in listed) == [1, 2, 3, 4, 5, 6, 7, 8]
        assert whole == {1, 2, 3, 4, 6, 7, 8}
        assert [v.version for v in pruned] == [5]
        assert pruned[0].content == "" and pruned[0].files is None
        assert await _inline(user, pruned[0].id) is None
        assert await store.prune_version_history(user, head.id) == 0
        assert await _held(user) == {_sha(a), _sha(b), _sha(c)}
        assert await _held(other) == {_sha(d)}
        stored = await versions.get_version(other, others.id)
        assert stored is not None and stored.files == [d]
    finally:
        await _cleanup(user, other)


@pytest.mark.asyncio(loop_scope="session")
async def test_a_version_written_before_the_store_reads_the_same_once_moved(server):
    user = str(uuid4())
    await _create_user(user)
    try:
        packaged = await _save(user, None)
        markdown_only = await _save(user, None, name="plain-skill")
        for version, legacy in (
            (packaged, [SCRIPT.model_dump()]),
            (markdown_only, None),
        ):
            await execute_raw_with_schema(
                'UPDATE {schema_prefix}"SkillVersion" '
                'SET "packageFiles" = $2::jsonb WHERE "id" = $1',
                version.id,
                json.dumps(legacy),
            )
        before = await versions.get_version(user, packaged.id)
        assert before is not None and before.files == [SCRIPT]

        assert await store.move_inline_package_files() >= 2
        assert await _legacy_rows(user) == 0

        rows = await query_raw_with_schema(
            'SELECT "id", "packageFiles", "packageManifest" '
            'FROM {schema_prefix}"SkillVersion" WHERE "userId" = $1',
            user,
        )
        shapes = {
            row["id"]: (row["packageFiles"], row["packageManifest"]) for row in rows
        }
        assert shapes[markdown_only.id] == (None, None)
        assert shapes[packaged.id][0] is None and shapes[packaged.id][1]
        after = await versions.get_version(user, packaged.id)
        assert after is not None and after.files == [SCRIPT]
        plain = await versions.get_version(user, markdown_only.id)
        assert plain is not None and plain.files is None
        assert await _held(user) == {_sha(SCRIPT)}
    finally:
        await _cleanup(user)


@pytest.mark.asyncio(loop_scope="session")
async def test_a_cleanup_waits_for_a_version_being_written_with_a_file_it_frees(
    server, mocker
):
    """A save finds the user already holds the file; before it lists it, the
    retention of another skill drops the only version listing it."""
    mocker.patch.object(store, "MAX_VERSIONS_PER_SKILL", 1)
    user = str(uuid4())
    await _create_user(user)
    spawned: list[asyncio.Task] = []
    try:
        await _save(user, [SCRIPT], name="old-skill")
        checked, resume = asyncio.Event(), asyncio.Event()
        real_query = store.query_raw_with_schema

        async def held_check_then_wait(query, *args, **kwargs):
            rows = await real_query(query, *args, **kwargs)
            if '"SkillFileContent"' in query:
                checked.set()
                await asyncio.wait_for(resume.wait(), timeout=30)
            return rows

        mocker.patch.object(store, "query_raw_with_schema", held_check_then_wait)
        write = asyncio.create_task(_save(user, [SCRIPT], name="new-skill"))
        spawned.append(write)
        await asyncio.wait_for(checked.wait(), timeout=30)
        mocker.patch.object(store, "query_raw_with_schema", real_query)

        cleanup = asyncio.create_task(_save(user, [], name="old-skill"))
        spawned.append(cleanup)
        await _until_blocked_or_done(cleanup, user)
        resume.set()
        written = await asyncio.wait_for(write, timeout=30)
        await asyncio.wait_for(cleanup, timeout=30)

        stored = await versions.get_version(user, written.id)
        assert stored is not None and stored.files == [SCRIPT]
        assert await _held(user) == {_sha(SCRIPT)}
    finally:
        await _settle(spawned)
        await _cleanup(user)


@pytest.mark.asyncio(loop_scope="session")
async def test_an_erasure_and_a_reviewed_save_with_files_do_not_deadlock(
    server, mocker
):
    """The save has locked its source's row, which the erasure deletes, when
    the erasure asks for the user's file lock."""
    user = str(uuid4())
    await _create_user(user)
    spawned: list[asyncio.Task] = []
    try:
        organization_id, _ = await _personal_tenancy(user)
        source = await _source(user)
        head = await versions.ensure_head(user, None, "reviewed-skill")
        source_locked, resume = asyncio.Event(), asyncio.Event()
        real_check = publication._require_no_terminal_review
        real_lock = org_segment.lock_user_files
        erasure_has_lock = asyncio.get_running_loop().create_future()

        async def check_then_wait(*args):
            source_locked.set()
            await asyncio.wait_for(resume.wait(), timeout=30)
            await real_check(*args)

        async def lock_and_tell(*args):
            await real_lock(*args)
            erasure_has_lock.set_result(None)

        mocker.patch.object(publication, "_require_no_terminal_review", check_then_wait)
        mocker.patch.object(org_segment, "lock_user_files", lock_and_tell)
        save = asyncio.create_task(
            publication.commit_version(
                user,
                head=head,
                draft=VersionDraft(
                    content="Procedure",
                    description="Test",
                    origin="saved_overnight",
                    files=[SCRIPT],
                ),
                expected_current_version=head.current_version,
                review=ReviewStamp(
                    source=source,
                    source_revision=source.revision,
                    policy_version=1,
                    run_id="run-1",
                ),
            )
        )
        spawned.append(save)
        await asyncio.wait_for(source_locked.wait(), timeout=30)
        erasure = asyncio.create_task(
            org_segment.delete_org_segment(user, organization_id)
        )
        spawned.append(erasure)
        await _until_blocked_or_done(erasure_has_lock, user)
        resume.set()

        assert (await asyncio.wait_for(save, timeout=30)).committed
        await asyncio.wait_for(erasure, timeout=30)
        assert await _held(user) == set()
    finally:
        await _settle(spawned)
        await _cleanup(user)


async def _until_blocked_or_done(task: asyncio.Future, user: str) -> None:
    for _ in range(300):
        if task.done():
            return
        waiting = await query_raw_with_schema(
            # This user's own file lock: another session's tests share the
            # database, and any ungranted lock would pass for the cleanup's.
            "WITH k AS (SELECT hashtextextended('skill-files:' || $1, 0) AS key) "
            "SELECT count(*) AS n FROM pg_locks l, k "
            "WHERE l.locktype = 'advisory' AND NOT l.granted AND l.objsubid = 1 "
            "AND l.classid = ((k.key >> 32) & 4294967295)::oid "
            "AND l.objid = (k.key & 4294967295)::oid",
            user,
        )
        if waiting[0]["n"]:
            return
        await asyncio.sleep(0.1)
    raise AssertionError("it neither finished nor waited")


@pytest.mark.asyncio(loop_scope="session")
async def test_a_source_cited_at_version_1_still_reaches_a_skill_past_its_cap(server):
    """Withdrawing a chat learned at v1 of a skill with more versions than the
    cap: the pruned v1 keeps the sources the walk seeds on and the links above
    it, so the newest version still goes unavailable."""
    user = str(uuid4())
    await _create_user(user)
    try:
        source = await _source(user)
        head = await versions.ensure_head(user, None, "sourced-skill")
        cited = await _edit(user, head, sources=[{"source_id": source.id}])
        newest = cited
        for _ in range(store.MAX_VERSIONS_PER_SKILL + 9):
            newest = await _edit(user, head, base_version_id=newest.id)

        seed = await versions.get_version(user, cited.id)
        assert seed is not None and seed.state == store.PRUNED_STATE
        assert seed.content == "" and seed.sources == [{"source_id": source.id}]

        affected = await versions.invalidate_source_versions(
            user, source.id, "withdrawn"
        )

        assert newest.id in {version.id for version in affected}
        walked = await versions.get_version(user, newest.id)
        assert walked is not None and walked.state == "invalidated"
    finally:
        await _cleanup(user)


@pytest.mark.asyncio(loop_scope="session")
async def test_the_version_a_withdrawal_falls_back_to_is_never_a_pruned_one(
    server, mocker
):
    """A pruned version has no body to restore, so a withdrawal that reaches
    the current version pauses the skill rather than falling back to one."""
    mocker.patch.object(store, "MAX_VERSIONS_PER_SKILL", 1)
    user = str(uuid4())
    await _create_user(user)
    try:
        head = await versions.ensure_head(user, None, "store-check")
        older = [await _save(user) for _ in range(2)]
        current = await _save(user)

        assert await versions.latest_independent_version_id(user, head.id) == current.id
        await versions.set_version_state(user, current.id, "invalidated")

        assert await versions.latest_independent_version_id(user, head.id) is None
        for version in older:
            stale = await versions.get_version(user, version.id)
            assert stale is not None and stale.state == store.PRUNED_STATE
    finally:
        await _cleanup(user)


@pytest.mark.asyncio(loop_scope="session")
async def test_retention_keeps_the_base_of_every_version_the_history_lists(
    server, mocker
):
    """The history detail reads the selected version's base, and the list is
    the retention's own size, so the oldest version it shows must open."""
    mocker.patch.object(store, "MAX_VERSIONS_PER_SKILL", 3)
    user = str(uuid4())
    await _create_user(user)
    try:
        saved = None
        for _ in range(6):
            saved = await _save(
                user, [SCRIPT], base_version_id=saved.id if saved else None
            )

        listed = await versions.list_versions(
            user, await _owner_key(user), "store-check", limit=3
        )

        assert [version.version for version in listed] == [6, 5, 4]
        for version in listed:
            assert version.base_version_id is not None
            base = await versions.get_version(user, version.base_version_id)
            assert (
                base is not None and base.content
            ), f"v{version.version} has nothing to compare against: base pruned"
    finally:
        await _cleanup(user)


@pytest.mark.asyncio(loop_scope="session")
async def test_a_version_pruned_mid_read_loses_its_files_and_lost_bytes_raise(
    server, mocker, caplog
):
    """``get_version`` reads the row, then the files: a save between the two
    prunes the version, while bytes gone from a version it left alone is a
    loss."""
    mocker.patch.object(store, "MAX_VERSIONS_PER_SKILL", 1)
    user = str(uuid4())
    await _create_user(user)
    try:
        doomed = await _save(user, [_file("only.md", "once")])
        real_read = versions.read_version_files

        async def prune_then_read(row):
            await _save(user, [_file("next.md", "other")])
            return await real_read(row)

        mocker.patch.object(versions, "read_version_files", prune_then_read)
        caught = await versions.get_version(user, doomed.id)
        assert caught is not None and caught.state == store.PRUNED_STATE
        assert caught.content == "" and caught.files is None

        mocker.patch.object(versions, "read_version_files", real_read)
        kept = await _save(user, [_file("kept.md", "here")])
        await execute_raw_with_schema(
            'DELETE FROM {schema_prefix}"SkillFileContent" WHERE "userId" = $1',
            user,
        )
        with caplog.at_level(logging.ERROR, logger=versions.logger.name):
            with pytest.raises(store.SkillVersionFilesMissingError):
                await versions.get_version(user, kept.id)
        assert any(kept.id in record.message for record in caplog.records)
    finally:
        await _cleanup(user)


@pytest.mark.asyncio(loop_scope="session")
async def test_a_pod_on_the_previous_release_still_reads_this_release_s_files(server):
    """Until the release that stops writing it, every version this one writes
    carries the inline copy a previous-release reader knows, beside the
    manifest. Retention clears both, so the bound still holds."""
    user = str(uuid4())
    await _create_user(user)
    try:
        saved = await _save(user, [SCRIPT])
        head = await versions.ensure_head(user, None, "committed-skill")
        committed = await publication.commit_version(
            user,
            head=head,
            draft=VersionDraft(
                content="Committed procedure",
                description="Test",
                origin="saved_overnight",
                files=[SCRIPT],
            ),
            expected_current_version=head.current_version,
        )
        assert committed.committed and committed.version is not None

        for version in (saved, committed.version):
            # What a pod on the previous release reads, and nothing else.
            inline = parse_version_files(await _inline(user, version.id))
            assert inline == [SCRIPT], f"v{version.version} has no inline copy"
    finally:
        await _cleanup(user)


@pytest.mark.asyncio(loop_scope="session")
async def test_the_move_leaves_a_version_this_release_wrote_alone(server):
    """A copy with a manifest beside it is this release's, not a legacy row:
    moving it would strip the copy a previous-release reader needs."""
    user = str(uuid4())
    await _create_user(user)
    try:
        current = await _save(user, [SCRIPT])
        legacy = await _save(user, None, name="legacy-skill")
        await execute_raw_with_schema(
            'UPDATE {schema_prefix}"SkillVersion" '
            'SET "packageFiles" = $2::jsonb WHERE "id" = $1',
            legacy.id,
            json.dumps([SCRIPT.model_dump()]),
        )

        assert await _legacy_rows(user) == 1
        assert await store.move_inline_package_files() >= 1

        assert await _inline(user, current.id) is not None
        assert await _legacy_rows(user) == 0
    finally:
        await _cleanup(user)


@pytest.mark.asyncio(loop_scope="session")
@pytest.mark.parametrize("already", ["archived", "invalidated", "stale"])
async def test_pruning_keeps_why_a_version_had_already_stopped_being_usable(
    server, mocker, already
):
    """Retention records that the content went; it does not restate why the
    version was unusable, in either order with a source withdrawal."""
    mocker.patch.object(store, "MAX_VERSIONS_PER_SKILL", 1)
    user = str(uuid4())
    await _create_user(user)
    try:
        doomed = await _save(user, [SCRIPT])
        await versions.set_version_state(user, doomed.id, already, "said so first")
        await _save(user, [_file("next.md", "other")])

        pruned = await versions.get_version(user, doomed.id)

        assert pruned is not None and pruned.content == ""
        assert pruned.state == already and pruned.state_reason == "said so first"
    finally:
        await _cleanup(user)


@pytest.mark.asyncio(loop_scope="session")
async def test_a_withdrawal_after_a_prune_reads_the_same_either_way(server, mocker):
    """The label a pruned version carries does not depend on whether the
    withdrawal or the prune ran first."""
    mocker.patch.object(store, "MAX_VERSIONS_PER_SKILL", 1)
    user = str(uuid4())
    await _create_user(user)
    try:
        source = await _source(user)
        head = await versions.ensure_head(user, None, "sourced-skill")
        cited = await _edit(user, head, sources=[{"source_id": source.id}])
        await _edit(user, head)
        await _edit(user, head)

        pruned = await versions.get_version(user, cited.id)
        assert pruned is not None and pruned.state == store.PRUNED_STATE

        await versions.invalidate_source_versions(user, source.id, "withdrawn")

        after = await versions.get_version(user, cited.id)
        assert after is not None and after.state == "invalidated"
        assert after.state_reason == "withdrawn"
    finally:
        await _cleanup(user)


@pytest.mark.asyncio(loop_scope="session")
async def test_a_publication_prunes_the_history_its_save_grew(server, mocker):
    """Retention runs at the end of the publication write too, not only the
    owner's own save."""
    mocker.patch.object(store, "MAX_VERSIONS_PER_SKILL", 1)
    user = str(uuid4())
    await _create_user(user)
    try:
        head = await versions.ensure_head(user, None, "published-skill")
        first = await publication.commit_version(
            user,
            head=head,
            draft=VersionDraft(
                content="First procedure",
                description="Test",
                origin="saved_overnight",
                files=[SCRIPT],
            ),
            expected_current_version=head.current_version,
        )
        assert first.committed and first.version is not None
        # `pending_write` is an open state, so the publication has to settle
        # before retention may touch it.
        await publication.complete_publication(
            user, version_id=first.version.id, review_id=None
        )
        head = await versions.ensure_head(user, None, "published-skill")
        second = await publication.commit_version(
            user,
            head=head,
            draft=VersionDraft(
                content="Second procedure",
                description="Test",
                origin="saved_overnight",
                files=[_file("other.md", "other")],
            ),
            expected_current_version=head.current_version,
        )

        assert second.committed
        pruned = await versions.get_version(user, first.version.id)
        assert pruned is not None and pruned.content == ""
        assert pruned.state == store.PRUNED_STATE
        assert await _inline(user, first.version.id) is None
    finally:
        await _cleanup(user)


@pytest.mark.asyncio(loop_scope="session")
async def test_a_prune_that_fails_is_logged_and_the_save_still_returns(
    server, mocker, caplog
):
    """``prune_version_history`` never raises: a save whose prune fails keeps
    its version, and the failure is reported rather than swallowed."""
    user = str(uuid4())
    await _create_user(user)
    try:

        def refuse():
            raise RuntimeError("no prune today")

        mocker.patch.object(store, "transaction", refuse)
        with caplog.at_level(logging.ERROR, logger=store.logger.name):
            saved = await _save(user, [SCRIPT])

        assert saved.id and saved.files == [SCRIPT]
        assert any("Could not prune" in record.message for record in caplog.records)
    finally:
        await _cleanup(user)


@pytest.mark.asyncio(loop_scope="session")
async def test_a_pruned_version_cannot_be_restored(server, mocker):
    """A pruned version has no body to restore, so the owner is told it can no
    longer be used rather than handed an empty skill."""
    mocker.patch.object(store, "MAX_VERSIONS_PER_SKILL", 1)
    user = str(uuid4())
    await _create_user(user)
    try:
        oldest = await _save(user)
        await _save(user)
        await _save(user)

        stale = await versions.get_version(user, oldest.id)
        assert stale is not None and stale.state == store.PRUNED_STATE

        outcome = await restore_version(
            user_id=user,
            expert_id=None,
            skill_name="store-check",
            version_id=oldest.id,
            actor_user_id=user,
        )

        assert outcome.status == "stale_eligibility"
    finally:
        await _cleanup(user)


async def _settle(tasks: list[asyncio.Task]) -> None:
    """No save still holding the user's lock when the user row goes."""
    for task in tasks:
        task.cancel()
    await asyncio.gather(*tasks, return_exceptions=True)


async def _edit(user: str, head, **kwargs):
    return await versions.create_version(
        user,
        head=head,
        content=f"Procedure {uuid4()}",
        description="Edit",
        triggers=[],
        origin="edited",
        **kwargs,
    )


async def _save(user: str, files=None, *, name: str = "store-check", **kwargs):
    head = await versions.ensure_head(user, None, name)
    return await versions.create_version(
        user,
        head=head,
        content=f"Run {uuid4()}",
        description="Store check",
        triggers=[],
        origin="saved_overnight",
        files=files,
        **kwargs,
    )


async def _legacy_rows(user: str) -> int:
    """This user's versions the move would still pick up."""
    rows = await query_raw_with_schema(
        'SELECT count(*) AS n FROM {schema_prefix}"SkillVersion" '
        'WHERE "userId" = $1 AND "packageFiles" IS NOT NULL '
        'AND "packageManifest" IS NULL',
        user,
    )
    return int(rows[0]["n"])


async def _inline(user: str, version_id: str):
    rows = await query_raw_with_schema(
        'SELECT "packageFiles" FROM {schema_prefix}"SkillVersion" '
        'WHERE "id" = $1 AND "userId" = $2',
        version_id,
        user,
    )
    return rows[0]["packageFiles"]
