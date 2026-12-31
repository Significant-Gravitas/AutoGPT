"""Shared files: one copy in an owner's ``_shared/`` folder that several of that
owner's skills point at with ``shared:`` instead of each carrying their own."""

import asyncio
import hashlib
import os
from unittest.mock import AsyncMock, MagicMock, patch

import pytest

from backend.copilot.model import ChatSession
from backend.copilot.tools import skill_shared, skills
from backend.copilot.tools.models import ErrorResponse
from backend.copilot.tools.skills import SkillFile
from backend.copilot.tools.skills_test import _FakeWorkspaceManager, _patch_skills_path
from backend.util.testing import DroppedCancel, cancel_left_running

USER = "user-1"


@pytest.fixture
def world():
    manager = _FakeWorkspaceManager()
    experts = MagicMock()
    experts.add_expert_skill_names = AsyncMock()
    with (
        _patch_skills_path(manager) as patched,
        patch("backend.copilot.tools.skills.experts_db", return_value=experts),
    ):
        yield manager, patched


async def _skill(name: str, shared: list[str] | None = None, **kwargs):
    await skills.store_user_skill(
        USER,
        name=name,
        description=f"{name} skill",
        body="Follow _shared/style.md",
        extra={"shared": shared} if shared is not None else None,
        **kwargs,
    )


async def _load(name: str):
    return await skills.ReadSkillTool()._execute(
        USER, ChatSession.new(USER, dry_run=False), name=name
    )


def _on_disk(patched, *parts: str) -> str:
    return os.path.join(patched.workdir, "skills", *parts)


def _read(path: str) -> str:
    with open(path) as handle:
        return handle.read()


def _lease(held: bool = True):
    lock = MagicMock()
    lock.refresh = AsyncMock(return_value=held)
    return lock


@pytest.mark.asyncio
async def test_two_skills_see_one_file_and_an_edit_reaches_both(
    world, fake_learning_store
):
    _, patched = world
    await skill_shared.store_shared_file(USER, "style.md", b"v1")
    await _skill("alpha", ["style.md"])
    await _skill("beta", ["style.md"])

    for name in ("alpha", "beta"):
        response = await _load(name)
        assert isinstance(response, skills.ReadSkillResponse)
        assert _read(_on_disk(patched, name, "_shared", "style.md")) == "v1"

    await skill_shared.store_shared_file(USER, "style.md", b"v2")

    for name in ("alpha", "beta"):
        assert isinstance(await _load(name), skills.ReadSkillResponse)
        assert _read(_on_disk(patched, name, "_shared", "style.md")) == "v2"


@pytest.mark.asyncio
async def test_a_skill_with_a_missing_shared_file_is_refused(
    world, fake_learning_store
):
    _, patched = world
    await _skill("alpha", ["gone.md", "style.md"])
    await skill_shared.store_shared_file(USER, "style.md", b"v1")

    response = await _load("alpha")

    assert isinstance(response, ErrorResponse)
    assert response.error == "skill_shared_missing"
    assert "gone.md" in response.message and "style.md" not in response.message
    # Nothing half-loaded was left in the working directory.
    assert not os.path.exists(_on_disk(patched, "alpha"))


@pytest.mark.asyncio
async def test_a_skill_that_names_no_shared_file_loads_as_before(
    world, fake_learning_store
):
    _, patched = world
    await skill_shared.store_shared_file(USER, "style.md", b"unused")
    await _skill(
        "plain",
        files=[SkillFile(relative_path="references/own.md", content=b"mine")],
    )

    response = await _load("plain")

    assert isinstance(response, skills.ReadSkillResponse)
    assert _read(_on_disk(patched, "plain", "references", "own.md")) == "mine"
    assert not os.path.exists(_on_disk(patched, "plain", "_shared"))


@pytest.mark.asyncio
async def test_dropping_a_reference_removes_the_file_on_the_next_load(
    world, fake_learning_store
):
    _, patched = world
    await skill_shared.store_shared_file(USER, "style.md", b"v1")
    await _skill("alpha", ["style.md"])
    await _load("alpha")
    assert os.path.exists(_on_disk(patched, "alpha", "_shared", "style.md"))

    await _skill("alpha", [])
    await _load("alpha")

    assert not os.path.exists(_on_disk(patched, "alpha", "_shared", "style.md"))


@pytest.mark.asyncio
async def test_a_shared_script_is_runnable_and_nested_paths_resolve(
    world, fake_learning_store
):
    _, patched = world
    await skill_shared.store_shared_file(USER, "scripts/run.sh", b"echo hi")
    await _skill("alpha", ["scripts/run.sh"])

    assert isinstance(await _load("alpha"), skills.ReadSkillResponse)

    assert os.access(
        _on_disk(patched, "alpha", "_shared", "scripts", "run.sh"), os.X_OK
    )


@pytest.mark.asyncio
async def test_a_pinned_version_still_reads_the_shared_file_as_it_is_now(
    world, fake_learning_store
):
    _, patched = world
    await skill_shared.store_shared_file(USER, "style.md", b"old")
    await _skill(
        "alpha",
        ["style.md"],
        files=[SkillFile(relative_path="references/own.md", content=b"pinned")],
    )
    await skill_shared.store_shared_file(USER, "style.md", b"new")

    assert isinstance(await _load("alpha"), skills.ReadSkillResponse)

    assert _read(_on_disk(patched, "alpha", "references", "own.md")) == "pinned"
    assert _read(_on_disk(patched, "alpha", "_shared", "style.md")) == "new"


@pytest.mark.asyncio
async def test_shared_files_belong_to_their_owner_only(world, fake_learning_store):
    manager, _ = world
    await skill_shared.store_shared_file(USER, "style.md", b"otto's")
    await skill_shared.store_shared_file(USER, "style.md", b"expert-a's", expert_id="a")

    assert "/skills/_shared/style.md" in manager.files
    assert "/experts/a/skills/_shared/style.md" in manager.files
    assert [f.path for f in await skill_shared.list_shared_files(USER)] == ["style.md"]
    assert await skill_shared.list_shared_files(USER, expert_id="b") == []

    # An expert whose own shared folder lacks the file cannot borrow Otto's.
    await skills.store_user_skill(
        USER,
        name="borrower",
        description="d",
        body="b",
        extra={"shared": ["style.md"]},
        expert_id="b",
    )
    loaded = await skills.read_user_skill_with_body(USER, "borrower", expert_id="b")
    assert loaded is not None
    with pytest.raises(skills.SkillPackageLoadError) as error:
        await skills.materialise_skill_package(
            manager,
            expert_id="b",
            name="borrower",
            session_id="s",
            version_files=None,
            shared=skills.shared_refs(loaded.extra),
        )
    assert error.value.error == "skill_shared_missing"


@pytest.mark.asyncio
async def test_a_used_file_cannot_be_deleted_until_the_skills_let_go(
    world, fake_learning_store
):
    manager, _ = world
    await skill_shared.store_shared_file(USER, "style.md", b"v1")
    await _skill("alpha", ["style.md"])
    await _skill("beta", ["style.md"])

    [listed] = await skill_shared.list_shared_files(USER)
    assert listed.used_by == ["alpha", "beta"]
    with pytest.raises(skill_shared.SharedFileInUseError) as blocked:
        await skill_shared.delete_shared_file(USER, "style.md")
    assert blocked.value.skills == ["alpha", "beta"]
    assert "/skills/_shared/style.md" in manager.files

    await _skill("alpha", [])
    await _skill("beta", [])
    assert await skill_shared.delete_shared_file(USER, "style.md") == "style.md"
    assert "/skills/_shared/style.md" not in manager.files
    with pytest.raises(skills.SkillNotFoundError):
        await skill_shared.delete_shared_file(USER, "style.md")


@pytest.mark.asyncio
async def test_shared_files_are_never_listed_as_skills(world, fake_learning_store):
    await skill_shared.store_shared_file(USER, "nested/SKILL.md", b"not a skill")
    await _skill("alpha")

    assert [s.name for s in await skills.list_user_skills(USER)] == ["alpha"]
    assert skills._root_skill_slug("/skills/_shared/SKILL.md", "/skills") is None


@pytest.mark.parametrize(
    "path", ["../x", "/abs", "SKILL.md", "_shared/x.md", ".hidden", "a//b", ""]
)
@pytest.mark.asyncio
async def test_unusable_shared_paths_are_refused(world, path):
    with pytest.raises(skills.SkillPackageError):
        await skill_shared.store_shared_file(USER, path, b"x")


@pytest.mark.asyncio
async def test_size_and_count_limits_apply_to_the_shared_files_once(world, monkeypatch):
    monkeypatch.setattr(skills, "MAX_SHARED_FILES", 2)
    await skill_shared.store_shared_file(USER, "a.md", b"1")
    await skill_shared.store_shared_file(USER, "b.md", b"1")
    await skill_shared.store_shared_file(USER, "b.md", b"2")  # replacing is not growing
    with pytest.raises(skills.SkillPackageError) as full:
        await skill_shared.store_shared_file(USER, "c.md", b"1")
    assert full.value.over_limit
    with pytest.raises(skills.SkillPackageError) as big:
        await skill_shared.store_shared_file(
            USER, "a.md", b"x" * (skills.MAX_PACKAGE_FILE_BYTES + 1)
        )
    assert big.value.over_limit


@pytest.mark.asyncio
async def test_a_secret_in_a_shared_file_is_refused(world):
    with pytest.raises(ValueError, match="content check"):
        await skill_shared.store_shared_file(
            USER, "notes.md", b"token = ghp_" + b"a1B2c3D4e5F6g7H8i9J0k1L2m3N4o5P6q7R8"
        )


@pytest.mark.asyncio
async def test_a_binary_asset_is_stored_without_a_text_check(world):
    stored = await skill_shared.store_shared_file(
        USER, "assets/logo.bin", b"\xff\xfe\x00"
    )
    assert stored.size_bytes == 3


@pytest.mark.asyncio
async def test_a_skill_cannot_carry_its_own_file_under_the_shared_name(
    world, fake_learning_store
):
    with pytest.raises(skills.SkillPackageError, match="reserved"):
        await _skill(
            "alpha",
            files=[SkillFile(relative_path="_shared/x.md", content=b"x")],
        )


@pytest.mark.parametrize(
    "shared",
    [
        "style.md",
        [1],
        ["../up.md"],
        ["/abs.md"],
        ["a.md"] * 0 + [""],
        ["_shared/x.md"],
    ],
)
@pytest.mark.asyncio
async def test_a_malformed_shared_list_is_refused_when_the_skill_is_saved(
    world, fake_learning_store, shared
):
    with pytest.raises(ValueError, match="shared"):
        await _skill("alpha", shared)


@pytest.mark.asyncio
async def test_a_shared_file_that_cannot_be_copied_fails_the_load(
    world, fake_learning_store
):
    manager, patched = world
    await skill_shared.store_shared_file(USER, "style.md", b"v1")
    await _skill("alpha", ["style.md"])
    original = manager.read_file

    async def missing_blob(path: str) -> bytes:
        if path.endswith("/_shared/style.md"):
            raise OSError("blob gone")
        return await original(path)

    manager.read_file = missing_blob
    response = await _load("alpha")

    assert isinstance(response, ErrorResponse)
    assert response.error == "skill_shared_unavailable"
    assert "style.md" in response.message
    assert not os.path.exists(_on_disk(patched, "alpha", "_shared", "style.md"))


@pytest.mark.asyncio
async def test_delete_sees_shared_refs_when_root_metadata_is_missing(
    world, fake_learning_store
):
    manager, _ = world
    await skill_shared.store_shared_file(USER, "style.md", b"v1")
    await _skill("alpha", ["style.md"])
    # A renamed root carries neither the registry's kind nor its cache.
    manager.metadata["/skills/alpha/SKILL.md"].pop("shared", None)
    manager.metadata["/skills/alpha/SKILL.md"].pop("kind", None)

    with pytest.raises(skill_shared.SharedFileInUseError) as blocked:
        await skill_shared.delete_shared_file(USER, "style.md")
    assert blocked.value.skills == ["alpha"]
    assert "/skills/_shared/style.md" in manager.files


@pytest.mark.asyncio
async def test_the_shared_library_has_a_total_size_cap(world, monkeypatch):
    monkeypatch.setattr(skills, "MAX_PACKAGE_BYTES", 8)
    await skill_shared.store_shared_file(USER, "a.md", b"12345")
    with pytest.raises(skills.SkillPackageError) as over:
        await skill_shared.store_shared_file(USER, "b.md", b"12345")
    assert over.value.over_limit
    await skill_shared.store_shared_file(USER, "a.md", b"12345678")


@pytest.mark.asyncio
async def test_a_write_that_lands_over_the_count_cap_is_rolled_back(world, monkeypatch):
    manager, _ = world
    monkeypatch.setattr(skills, "MAX_SHARED_FILES", 1)
    await skill_shared.store_shared_file(USER, "a.md", b"1")
    manager.files["/skills/_shared/b.md"] = b"2"
    manager.metadata["/skills/_shared/b.md"] = {}

    with pytest.raises(skills.SkillPackageError) as over:
        await skill_shared._rollback_shared_overflow(
            manager,
            None,
            _lease(),
            full="/skills/_shared/b.md",
            created=True,
            previous=None,
            previous_meta=None,
        )
    assert over.value.over_limit
    assert "/skills/_shared/b.md" not in manager.files
    assert "/skills/_shared/a.md" in manager.files


def test_references_are_read_in_order_once_each():
    refs = skills.shared_refs({"shared": ["b.md", "a.md", "b.md", 3]})
    assert refs == ("b.md", "a.md")
    assert skills.shared_refs({}) == ()
    assert skills.shared_refs({"shared": "a.md"}) == ()


def test_the_shared_list_survives_a_render_and_parse_round_trip():
    parsed = skills.ParsedSkill(
        name="alpha", description="d", body="b", extra={"shared": ["x/y.md"]}
    )
    again = skills.parse_skill_markdown(skills.render_skill_markdown(parsed))
    assert again is not None and again.extra["shared"] == ["x/y.md"]


@pytest.mark.asyncio
async def test_registry_written_roots_are_not_read_to_find_their_references(
    world, fake_learning_store
):
    manager, _ = world
    await skill_shared.store_shared_file(USER, "style.md", b"v1")
    await _skill("alpha", ["style.md"])
    await _skill("plain")
    reads: list[str] = []
    original = manager.read_file

    async def counting(path: str) -> bytes:
        reads.append(path)
        return await original(path)

    manager.read_file = counting
    [listed] = await skill_shared.list_shared_files(USER)

    assert listed.used_by == ["alpha"]
    assert not [path for path in reads if path.endswith("SKILL.md")]


@pytest.mark.asyncio
async def test_a_root_that_cannot_be_read_blocks_the_delete(world, fake_learning_store):
    manager, _ = world
    await skill_shared.store_shared_file(USER, "style.md", b"v1")
    await _skill("alpha", ["style.md"])
    manager.metadata["/skills/alpha/SKILL.md"] = {}  # as after a rename
    original = manager.read_file

    async def unreadable(path: str) -> bytes:
        if path.endswith("/alpha/SKILL.md"):
            raise OSError("blob gone")
        return await original(path)

    manager.read_file = unreadable
    with pytest.raises(skill_shared.SharedUsageUnavailableError):
        await skill_shared.delete_shared_file(USER, "style.md")
    assert "/skills/_shared/style.md" in manager.files
    # Showing usage does not need the answer to be complete.
    [listed] = await skill_shared.list_shared_files(USER)
    assert listed.used_by == []


@pytest.mark.asyncio
async def test_a_shared_file_whose_old_blob_is_gone_can_be_replaced(
    world, fake_learning_store
):
    manager, _ = world
    await skill_shared.store_shared_file(USER, "style.md", b"v1")
    original = manager.read_file

    async def unreadable(path: str) -> bytes:
        if path.endswith("/_shared/style.md"):
            raise OSError("blob gone")
        return await original(path)

    manager.read_file = unreadable
    stored = await skill_shared.store_shared_file(USER, "style.md", b"v2")

    assert stored.path == "style.md"
    assert manager.files["/skills/_shared/style.md"] == b"v2"


@pytest.mark.asyncio
async def test_a_rollback_leaves_a_file_a_later_upload_replaced(world, monkeypatch):
    manager, _ = world
    monkeypatch.setattr(skills, "MAX_SHARED_FILES", 1)
    manager.files["/skills/_shared/a.md"] = b"1"
    manager.metadata["/skills/_shared/a.md"] = {}
    manager.files["/skills/_shared/b.md"] = b"newer upload"
    manager.metadata["/skills/_shared/b.md"] = {}

    with pytest.raises(skills.SkillPackageError):
        await skill_shared._rollback_shared_overflow(
            manager,
            None,
            _lease(),
            full="/skills/_shared/b.md",
            created=True,
            previous=None,
            previous_meta=None,
            written_checksum="checksum of the write being rolled back",
        )
    assert manager.files["/skills/_shared/b.md"] == b"newer upload"


@pytest.mark.asyncio
async def test_a_failed_shared_load_does_not_leave_a_stale_manifest(
    world, fake_learning_store
):
    manager, patched = world
    await skill_shared.store_shared_file(USER, "a.md", b"a1")
    await skill_shared.store_shared_file(USER, "b.md", b"b1")
    await _skill("alpha", ["a.md", "b.md"])
    assert isinstance(await _load("alpha"), skills.ReadSkillResponse)

    await skill_shared.store_shared_file(USER, "a.md", b"a2")
    await skill_shared.store_shared_file(USER, "b.md", b"b2")
    original = manager.read_file

    async def broken_b(path: str) -> bytes:
        if path.endswith("/_shared/b.md"):
            raise OSError("blob gone")
        return await original(path)

    manager.read_file = broken_b
    failed = await _load("alpha")
    assert isinstance(failed, ErrorResponse)
    assert failed.error == "skill_shared_unavailable"

    # a.md went back to what the manifest last recorded for it, while the
    # working directory holds the v2 the failed load wrote.
    manager.read_file = original
    await skill_shared.store_shared_file(USER, "a.md", b"a1")
    assert isinstance(await _load("alpha"), skills.ReadSkillResponse)
    assert _read(_on_disk(patched, "alpha", "_shared", "a.md")) == "a1"


@pytest.mark.parametrize(
    "previous, held", [(None, True), (b"old", False)], ids=["unreadable", "lease-lost"]
)
@pytest.mark.asyncio
async def test_a_replacement_that_cannot_be_restored_is_kept(
    world, monkeypatch, previous, held
):
    manager, _ = world
    monkeypatch.setattr(skills, "MAX_SHARED_FILES", 0)
    logger = MagicMock()
    monkeypatch.setattr(skill_shared, "logger", logger)
    manager.files["/skills/_shared/a.md"] = b"new"
    manager.metadata["/skills/_shared/a.md"] = {}

    lock = _lease(held)

    await skill_shared._rollback_shared_overflow(
        manager,
        None,
        lock,
        full="/skills/_shared/a.md",
        created=False,
        previous=previous,
        previous_meta=None,
    )

    assert manager.files["/skills/_shared/a.md"] == b"new"
    logger.warning.assert_called_once()
    assert lock.refresh.await_count == (0 if previous is None else 1)


@pytest.mark.asyncio
async def test_a_store_tells_the_rollback_what_it_wrote(
    world, fake_learning_store, monkeypatch
):
    manager, _ = world
    rollback = AsyncMock()
    monkeypatch.setattr(skill_shared, "_rollback_shared_overflow", rollback)
    original = manager.write_file

    async def returning_the_row(**kwargs):
        await original(**kwargs)
        return await manager.get_file_info_by_path(kwargs["path"])

    manager.write_file = returning_the_row

    await skill_shared.store_shared_file(USER, "style.md", b"v1")
    await skill_shared.store_shared_file(USER, "style.md", b"v2")

    first, second = [call.kwargs for call in rollback.await_args_list]
    assert first["created"] and not second["created"]
    assert second["previous"] == b"v1"
    assert second["written_checksum"] == hashlib.sha256(b"v2").hexdigest()


@pytest.mark.asyncio
async def test_the_write_lease_is_renewed_while_the_write_runs(monkeypatch):
    monkeypatch.setattr(skills, "_SKILL_WRITE_LOCK_TTL_SECONDS", 0.003)
    renewed_twice = asyncio.Event()

    async def refresh() -> bool:
        if lock.refresh.await_count > 1:
            renewed_twice.set()
        return True

    lock = _lease()
    lock.refresh.side_effect = refresh

    async with skill_shared._keeping_lease(lock):
        await asyncio.wait_for(renewed_twice.wait(), timeout=10)
    renewals = lock.refresh.await_count
    await asyncio.sleep(0.01)

    assert lock.refresh.await_count == renewals


@pytest.mark.asyncio
async def test_a_dropped_cancel_still_ends_the_lease_renewal(monkeypatch):
    monkeypatch.setattr(skills, "_SKILL_WRITE_LOCK_TTL_SECONDS", 0.003)
    refresh = DroppedCancel()
    lock = _lease()
    lock.refresh.side_effect = refresh.call

    async def write() -> None:
        async with skill_shared._keeping_lease(lock):
            await refresh.in_flight.wait()

    writing = asyncio.create_task(write())
    try:
        await asyncio.wait_for(asyncio.shield(writing), timeout=10)
    finally:
        await cancel_left_running(writing)

    assert refresh.dropped
    assert lock.refresh.await_count == 1


@pytest.mark.asyncio
async def test_a_save_without_the_lock_cannot_add_a_reference(
    world, fake_learning_store, monkeypatch
):
    manager, _ = world
    monkeypatch.setattr(
        skills, "_acquire_skill_write_lock", AsyncMock(return_value=None)
    )

    with pytest.raises(skills.SkillWriteLockError):
        await _skill("alpha", ["style.md"])
    await _skill("plain")

    assert "/skills/alpha/SKILL.md" not in manager.files
    assert "/skills/plain/SKILL.md" in manager.files


@pytest.mark.asyncio
async def test_a_root_that_is_not_text_does_not_block_a_delete(
    world, fake_learning_store
):
    manager, _ = world
    await skill_shared.store_shared_file(USER, "style.md", b"v1")
    manager.files["/skills/binary/SKILL.md"] = b"\xff\xfe\x00"
    manager.metadata["/skills/binary/SKILL.md"] = {}

    await skill_shared.delete_shared_file(USER, "style.md")

    assert "/skills/_shared/style.md" not in manager.files


@pytest.mark.parametrize("expert_id", [None, "expert-1"])
@pytest.mark.asyncio
async def test_shared_files_use_the_registry_organization_skill_saves_use(
    world, monkeypatch, expert_id
):
    manager, _ = world
    resolve = AsyncMock(return_value=MagicMock(organization_id="org-9"))
    registry = MagicMock(resolve_skill_registry_scope=resolve)
    monkeypatch.setattr(skills, "skill_learning_db", lambda: registry)
    managers = AsyncMock(return_value=manager)
    monkeypatch.setattr(skills, "_get_user_skill_manager", managers)
    lock = AsyncMock(return_value=None)
    monkeypatch.setattr(skills, "_acquire_skill_write_lock", lock)
    owner = {"expert_id": expert_id, "organization_id": "org-asked"}

    with pytest.raises(skills.SkillWriteLockError):
        await skill_shared.store_shared_file(USER, "style.md", b"v1", **owner)
    with pytest.raises(skills.SkillWriteLockError):
        await skill_shared.delete_shared_file(USER, "style.md", **owner)
    await skill_shared.list_shared_files(USER, **owner)

    assert resolve.await_args.args == (USER, expert_id, "org-asked")
    for call in managers.await_args_list + lock.await_args_list:
        assert call.kwargs["organization_id"] == "org-9"


@pytest.mark.asyncio
async def test_a_reference_dropped_after_a_failed_load_is_still_pruned(
    world, fake_learning_store
):
    manager, patched = world
    await skill_shared.store_shared_file(USER, "a.md", b"a1")
    await skill_shared.store_shared_file(USER, "b.md", b"b1")
    await _skill("alpha", ["a.md", "b.md"])
    await _load("alpha")
    await skill_shared.store_shared_file(USER, "a.md", b"a2")
    await skill_shared.store_shared_file(USER, "b.md", b"b2")
    original = manager.read_file

    async def broken_b(path: str) -> bytes:
        if path.endswith("/_shared/b.md"):
            raise OSError("blob gone")
        return await original(path)

    manager.read_file = broken_b
    assert isinstance(await _load("alpha"), ErrorResponse)
    manager.read_file = original
    await _skill("alpha", [])
    await _load("alpha")

    assert not os.path.exists(_on_disk(patched, "alpha", "_shared", "a.md"))


@pytest.mark.asyncio
async def test_copying_a_skill_to_an_expert_brings_its_shared_files(
    world, fake_learning_store
):
    manager, _ = world
    skills.experts_db().add_expert_skill_name = AsyncMock()
    await skill_shared.store_shared_file(USER, "scripts/run.sh", b"echo hi")
    await _skill("alpha", ["scripts/run.sh"])

    assert await skills.copy_skill_to_expert(USER, "expert-1", "alpha") == "alpha"

    copied = "/experts/expert-1/skills/_shared/scripts/run.sh"
    assert manager.files[copied] == b"echo hi"
    [listed] = await skill_shared.list_shared_files(USER, expert_id="expert-1")
    assert listed.used_by == ["alpha"]


@pytest.mark.asyncio
async def test_copying_never_overwrites_an_experts_different_shared_file(
    world, fake_learning_store
):
    manager, _ = world
    await skill_shared.store_shared_file(USER, "new.md", b"new")
    await skill_shared.store_shared_file(USER, "style.md", b"ottos")
    await skill_shared.store_shared_file(
        USER, "style.md", b"experts", expert_id="expert-1"
    )
    await _skill("alpha", ["new.md", "style.md"])

    with pytest.raises(skills.SkillPackageError, match="style.md"):
        await skills.copy_skill_to_expert(USER, "expert-1", "alpha")

    assert manager.files["/experts/expert-1/skills/_shared/style.md"] == b"experts"
    assert "/experts/expert-1/skills/_shared/new.md" not in manager.files
    assert "/experts/expert-1/skills/alpha/SKILL.md" not in manager.files


@pytest.mark.parametrize(
    "theirs, refused",
    [(b"experts", True), (b"ottos", False)],
    ids=["different", "same"],
)
@pytest.mark.asyncio
async def test_an_upload_during_a_copy_is_not_overwritten(
    world, fake_learning_store, monkeypatch, theirs, refused
):
    manager, _ = world
    skills.experts_db().add_expert_skill_name = AsyncMock()
    await skill_shared.store_shared_file(USER, "style.md", b"ottos")
    await _skill("alpha", ["style.md"])
    uploaded = "/experts/expert-1/skills/_shared/style.md"
    acquire = skills._acquire_skill_write_lock

    async def after_an_upload(*args, **kwargs):
        # Lands between the copy's conflict check and its write.
        manager.files.setdefault(uploaded, theirs)
        manager.metadata.setdefault(uploaded, {})
        return await acquire(*args, **kwargs)

    monkeypatch.setattr(skills, "_acquire_skill_write_lock", after_an_upload)

    if refused:
        with pytest.raises(skills.SkillPackageError, match="style.md"):
            await skills.copy_skill_to_expert(USER, "expert-1", "alpha")
    else:
        await skills.copy_skill_to_expert(USER, "expert-1", "alpha")

    assert manager.files[uploaded] == theirs


async def _sibling_skill(name: str, body: str, shared: list[str] | None = None):
    """A skill written for a layout where ``_shared/`` sits beside the skills."""
    await skills.store_user_skill(
        USER,
        name=name,
        description=f"{name} skill",
        body=body,
        extra={"shared": shared} if shared is not None else None,
    )


@pytest.mark.parametrize(
    "body, expected",
    [
        ("See ../_shared/a.md.", ("a.md",)),
        ("`bash ../_shared/scripts/run.sh --x`", ("scripts/run.sh",)),
        ("[rules](../_shared/refs/r.md) and ../_shared/refs/r.md", ("refs/r.md",)),
        ("Everything in ../_shared/", ()),
        ("Follow _shared/a.md", ()),
        (".../_shared/a.md or x../_shared/a.md", ()),
        ("../_shared/./a.md and ../_shared/refs//b.md", ("a.md", "refs/b.md")),
        ("../_shared/refs/../a.md...", ("a.md",)),
        ("../_shared/../x.md ../_shared/a/../../x.md ../_shared/./", ()),
    ],
)
def test_sibling_mentions_are_read_out_of_the_body(body, expected):
    parsed = skills.ParsedSkill(name="a", description="a", body=body, triggers=[])

    assert skills.used_shared(parsed) == expected


@pytest.mark.asyncio
async def test_a_sibling_mention_puts_the_whole_folder_beside_the_skills(
    world, fake_learning_store
):
    _, patched = world
    await skill_shared.store_shared_file(USER, "scripts/run.sh", b"echo hi")
    await skill_shared.store_shared_file(USER, "references/imported.md", b"never named")
    await _sibling_skill("alpha", "Run ../_shared/scripts/run.sh")

    response = await _load("alpha")

    assert isinstance(response, skills.ReadSkillResponse)
    script = _on_disk(patched, "_shared", "scripts", "run.sh")
    assert _read(script) == "echo hi"
    assert os.access(script, os.X_OK)
    assert _read(_on_disk(patched, "_shared", "references", "imported.md"))
    assert not os.path.exists(_on_disk(patched, "alpha", "_shared"))


@pytest.mark.asyncio
async def test_files_under_a_named_folder_count_as_used(world, fake_learning_store):
    manager, _ = world
    await skill_shared.store_shared_file(USER, "scripts/run.sh", b"echo hi")
    await skill_shared.store_shared_file(USER, "scripts-old/run.sh", b"echo old")
    await _sibling_skill("alpha", "Run what is in ../_shared/scripts/ first")

    used_by = {f.path: f.used_by for f in await skill_shared.list_shared_files(USER)}
    assert used_by == {"scripts/run.sh": ["alpha"], "scripts-old/run.sh": []}
    with pytest.raises(skill_shared.SharedFileInUseError) as blocked:
        await skill_shared.delete_shared_file(USER, "scripts/run.sh")
    assert blocked.value.skills == ["alpha"]
    assert "/skills/_shared/scripts/run.sh" in manager.files
    assert await skill_shared.delete_shared_file(USER, "scripts-old/run.sh")


@pytest.mark.asyncio
async def test_a_removed_shared_file_leaves_the_folder_on_the_next_load(
    world, fake_learning_store
):
    _, patched = world
    await skill_shared.store_shared_file(USER, "keep.md", b"keep")
    await skill_shared.store_shared_file(USER, "old.md", b"old")
    await _sibling_skill("alpha", "Read ../_shared/keep.md")
    await _load("alpha")

    await skill_shared.delete_shared_file(USER, "old.md")
    await _load("alpha")

    assert os.path.exists(_on_disk(patched, "_shared", "keep.md"))
    assert not os.path.exists(_on_disk(patched, "_shared", "old.md"))


@pytest.mark.parametrize(
    "body, named",
    [("Read ../_shared/a.md", "a.md"), ("Helpers live in ../_shared/", None)],
    ids=["a named file", "the folder alone"],
)
@pytest.mark.asyncio
async def test_a_sibling_mention_with_no_shared_files_is_noted_not_refused(
    world, fake_learning_store, body, named
):
    await _sibling_skill("alpha", body)

    response = await _load("alpha")

    assert isinstance(response, skills.ReadSkillResponse)
    assert "there are no shared files" in response.message
    if named:
        assert f"not in the shared files: {named}." in response.message


@pytest.mark.asyncio
async def test_emptying_the_shared_folder_removes_the_copies_on_the_next_load(
    world, fake_learning_store
):
    _, patched = world
    await skill_shared.store_shared_file(USER, "a.md", b"a")
    await _sibling_skill("alpha", "Helpers live in ../_shared/")
    assert isinstance(await _load("alpha"), skills.ReadSkillResponse)

    await skill_shared.delete_shared_file(USER, "a.md")

    assert isinstance(await _load("alpha"), skills.ReadSkillResponse)
    assert not os.path.exists(_on_disk(patched, "_shared", "a.md"))


@pytest.mark.asyncio
async def test_a_root_stored_before_shared_files_still_blocks_the_delete(
    world, fake_learning_store
):
    manager, _ = world
    await skill_shared.store_shared_file(USER, "scripts/fmt.py", b"fmt")
    await _sibling_skill("alpha", "Run ../_shared/scripts/fmt.py")
    # A root written before shared files existed has the kind marker and no list.
    del manager.metadata["/skills/alpha/SKILL.md"]["shared"]

    [listed] = await skill_shared.list_shared_files(USER)
    assert listed.used_by == ["alpha"]
    with pytest.raises(skill_shared.SharedFileInUseError):
        await skill_shared.delete_shared_file(USER, "scripts/fmt.py")


@pytest.mark.asyncio
async def test_storing_a_shared_file_reads_no_skills(world, fake_learning_store):
    manager, _ = world
    await _skill("alpha")
    del manager.metadata["/skills/alpha/SKILL.md"]["shared"]
    original = manager.read_file
    reads: list[str] = []

    async def counting(path: str) -> bytes:
        reads.append(path)
        return await original(path)

    manager.read_file = counting

    await skill_shared.store_shared_file(USER, "a.md", b"a")

    assert not [path for path in reads if path.endswith("SKILL.md")]


@pytest.mark.asyncio
async def test_two_owners_shared_files_do_not_share_a_working_folder(
    world, fake_learning_store, monkeypatch
):
    _, patched = world
    await skill_shared.store_shared_file(USER, "lint.sh", b"otto")
    await skill_shared.store_shared_file(USER, "only.md", b"otto only")
    await skill_shared.store_shared_file(
        USER, "lint.sh", b"expert", expert_id="expert-1"
    )
    await _sibling_skill("dev", "Run ../_shared/lint.sh")
    await skills.store_user_skill(
        USER,
        name="review",
        description="review skill",
        body="Run ../_shared/lint.sh",
        expert_id="expert-1",
    )
    session = ChatSession.new(USER, dry_run=False)
    assert isinstance(await _load("dev"), skills.ReadSkillResponse)

    owner = skills.SkillOwner(expert_id="expert-1", scope=None)
    monkeypatch.setattr(skills, "resolve_skill_owner", AsyncMock(return_value=owner))
    response = await skills.ReadSkillTool()._execute(
        USER, session, name="review", expert_id="expert-1"
    )

    assert isinstance(response, skills.ReadSkillResponse)
    assert _read(_on_disk(patched, "_shared", "lint.sh")) == "otto"
    assert _read(_on_disk(patched, "_shared", "only.md")) == "otto only"
    theirs = os.path.join(patched.workdir, "skills-expert-1", "_shared", "lint.sh")
    assert _read(theirs) == "expert"
    assert os.path.dirname(theirs) in response.message


@pytest.mark.asyncio
async def test_removing_carried_files_works_out_usage_once(
    world, fake_learning_store, monkeypatch
):
    manager, _ = world
    for name in ("a.md", "b.md", "c.md"):
        await skill_shared.store_shared_file(USER, name, name.encode())
    await _sibling_skill("alpha", "Read ../_shared/")
    await skills.store_user_skill(
        USER, name="old", description="d", body="b", expert_id="expert-1"
    )
    root = "/experts/expert-1/skills/old/SKILL.md"
    del manager.metadata[root]["shared"]
    monkeypatch.setattr(skills, "MAX_SKILLS_PER_EXPERT", 1)
    original = manager.read_file
    reads: list[str] = []

    async def counting(path: str) -> bytes:
        reads.append(path)
        return await original(path)

    manager.read_file = counting

    with pytest.raises(skills.SkillLimitError):
        await skills.copy_skill_to_expert(USER, "expert-1", "alpha")

    assert reads.count(root) == 1
    assert not [p for p in manager.files if p.startswith("/experts/expert-1/skills/_")]


@pytest.mark.asyncio
async def test_copying_a_skill_whose_shared_file_is_missing_names_it(
    world, fake_learning_store
):
    manager, _ = world
    await skill_shared.store_shared_file(USER, "here.md", b"here")
    await _skill("alpha", ["here.md", "gone.md"])

    with pytest.raises(skills.SkillPackageError, match="gone.md"):
        await skills.copy_skill_to_expert(USER, "expert-1", "alpha")

    assert not [p for p in manager.files if p.startswith("/experts/expert-1/")]


@pytest.mark.asyncio
async def test_a_refused_skill_copy_leaves_no_shared_files_behind(
    world, fake_learning_store, monkeypatch
):
    manager, _ = world
    await skill_shared.store_shared_file(USER, "new.md", b"new")
    await skill_shared.store_shared_file(USER, "kept.md", b"same")
    await skill_shared.store_shared_file(USER, "kept.md", b"same", expert_id="expert-1")
    await _skill("alpha", ["new.md", "kept.md"])
    monkeypatch.setattr(skills, "MAX_SKILLS_PER_EXPERT", 0)

    with pytest.raises(skills.SkillLimitError):
        await skills.copy_skill_to_expert(USER, "expert-1", "alpha")

    assert [p for p in manager.files if p.startswith("/experts/expert-1/")] == [
        "/experts/expert-1/skills/_shared/kept.md"
    ]


@pytest.mark.asyncio
async def test_a_named_but_absent_shared_file_is_noted_not_refused(
    world, fake_learning_store
):
    await skill_shared.store_shared_file(USER, "refs/here.md", b"here")
    await _sibling_skill("alpha", "Read ../_shared/refs/ and ../_shared/gone.md")

    response = await _load("alpha")

    assert isinstance(response, skills.ReadSkillResponse)
    assert "not in the shared files: gone.md." in response.message


@pytest.mark.asyncio
async def test_a_mentioned_shared_file_cannot_be_deleted(world, fake_learning_store):
    await skill_shared.store_shared_file(USER, "a.md", b"a")
    await _sibling_skill("alpha", "Read ../_shared/a.md")

    [listed] = await skill_shared.list_shared_files(USER)
    assert listed.used_by == ["alpha"]
    with pytest.raises(skill_shared.SharedFileInUseError):
        await skill_shared.delete_shared_file(USER, "a.md")


@pytest.mark.asyncio
async def test_the_whole_folder_counts_against_the_load_cap(
    world, fake_learning_store, monkeypatch
):
    _, patched = world
    await skill_shared.store_shared_file(USER, "a.md", b"a" * 40)
    await skill_shared.store_shared_file(USER, "b.md", b"b" * 40)
    await _sibling_skill("alpha", "Read ../_shared/a.md")
    monkeypatch.setattr(skills, "MAX_PACKAGE_BYTES", 60)

    response = await _load("alpha")

    assert isinstance(response, ErrorResponse)
    assert response.error == "skill_package_too_large"
    assert not os.path.exists(_on_disk(patched, "_shared"))


@pytest.mark.asyncio
async def test_copying_a_sibling_skill_to_an_expert_brings_the_whole_folder(
    world, fake_learning_store
):
    manager, _ = world
    skills.experts_db().add_expert_skill_name = AsyncMock()
    await skill_shared.store_shared_file(USER, "a.md", b"a")
    await skill_shared.store_shared_file(USER, "imported.md", b"never named")
    await _sibling_skill("alpha", "Read ../_shared/a.md")

    await skills.copy_skill_to_expert(USER, "expert-1", "alpha")

    for name in ("a.md", "imported.md"):
        assert f"/experts/expert-1/skills/_shared/{name}" in manager.files


@pytest.mark.asyncio
async def test_usage_reads_older_skills_together(world, fake_learning_store):
    manager, _ = world
    await skill_shared.store_shared_file(USER, "style.md", b"v1")
    for name in ("alpha", "beta"):
        await _skill(name, ["style.md"])
        manager.metadata[f"/skills/{name}/SKILL.md"] = {}
    both_reading = asyncio.Barrier(2)
    original = manager.read_file

    async def together(path: str) -> bytes:
        async with asyncio.timeout(10):
            await both_reading.wait()
        return await original(path)

    manager.read_file = together

    [listed] = await skill_shared.list_shared_files(USER)

    assert listed.used_by == ["alpha", "beta"]


@pytest.mark.asyncio
async def test_copying_reads_no_blob_the_expert_has_and_locks_once(
    world, fake_learning_store, monkeypatch
):
    manager, _ = world
    skills.experts_db().add_expert_skill_name = AsyncMock()
    for path in ("kept.md", "new-1.md", "new-2.md"):
        await skill_shared.store_shared_file(USER, path, path.encode())
    await skill_shared.store_shared_file(
        USER, "kept.md", b"kept.md", expert_id="expert-1"
    )
    await _skill("alpha", ["kept.md", "new-1.md", "new-2.md"])
    manager.reads.clear()
    acquire = AsyncMock(side_effect=skills._acquire_skill_write_lock)
    monkeypatch.setattr(skills, "_acquire_skill_write_lock", acquire)

    await skills.copy_skill_to_expert(USER, "expert-1", "alpha")

    shared_reads = sorted(p for p in manager.reads if "/_shared/" in p)
    assert shared_reads == ["/skills/_shared/new-1.md", "/skills/_shared/new-2.md"]
    # One for the shared files, one for the skill itself.
    assert acquire.await_count == 2


@pytest.mark.parametrize(
    "limit, error",
    [(5, "skill_shared_too_large"), (400, "skill_package_too_large")],
    ids=["shared-alone", "with-the-skill"],
)
@pytest.mark.asyncio
async def test_listed_shared_files_over_the_size_cap_are_refused(
    world, fake_learning_store, monkeypatch, limit, error
):
    _, patched = world
    await skill_shared.store_shared_file(USER, "big.md", b"x" * 300)
    await _skill(
        "alpha",
        ["big.md"],
        files=[SkillFile(relative_path="references/own.md", content=b"y" * 200)],
    )
    monkeypatch.setattr(skills, "MAX_PACKAGE_BYTES", limit)

    response = await _load("alpha")

    assert isinstance(response, ErrorResponse)
    assert response.error == error
    assert not os.path.exists(_on_disk(patched, "alpha"))


@pytest.mark.asyncio
async def test_a_shared_folder_over_the_size_cap_copies_nothing(
    world, fake_learning_store, monkeypatch
):
    _, patched = world
    await skill_shared.store_shared_file(USER, "big.md", b"x" * 300)
    await skills.store_user_skill(
        USER,
        name="alpha",
        description="alpha skill",
        body="See ../_shared/big.md",
        files=[SkillFile(relative_path="references/own.md", content=b"mine")],
    )
    monkeypatch.setattr(skills, "MAX_PACKAGE_BYTES", 200)

    response = await _load("alpha")

    assert isinstance(response, ErrorResponse)
    assert response.error == "skill_package_too_large"
    assert not os.path.exists(_on_disk(patched, "alpha"))
