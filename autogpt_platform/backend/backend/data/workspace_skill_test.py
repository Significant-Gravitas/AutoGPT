import asyncio
import uuid
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager, nullcontext
from pathlib import Path
from unittest.mock import AsyncMock, patch

import pytest
import pytest_asyncio
from prisma import Json
from prisma.errors import UniqueViolationError

from backend.data import db
from backend.data.skill_capacity import MAX_SKILLS_PER_EXPERT, SkillLimitError
from backend.data.workspace import (
    WorkspaceFile,
    rename_workspace_file,
    workspace_scope_key,
)
from backend.data.workspace_skill import (
    WorkspaceSkillFile,
    WorkspaceSkillWrite,
    publish_workspace_skill_file,
    skill_root_has_room,
)
from backend.util.workspace import SkillPackageFile, WorkspaceManager
from backend.util.workspace_storage import LocalWorkspaceStorage


@pytest_asyncio.fixture(loop_scope="session")
async def workspace_id() -> AsyncIterator[str]:
    owned_connection = not db.is_connected()
    if owned_connection:
        await db.connect()
    user_id = str(uuid.uuid4())
    await db.prisma.user.create(
        data={"id": user_id, "email": f"capacity-{user_id}@example.com"}
    )
    workspace = await db.prisma.userworkspace.create(data={"userId": user_id})
    try:
        yield workspace.id
    finally:
        await db.prisma.user.delete(where={"id": user_id})
        if owned_connection:
            await db.disconnect()


def write(
    workspace_id: str, slug: str, folder: str = "/skills", overwrite: bool = True
):
    file_id = str(uuid.uuid4())
    return WorkspaceSkillWrite(
        workspace_id=workspace_id,
        file_id=file_id,
        name="SKILL.md",
        path=f"{folder}/{slug}/SKILL.md",
        storage_path=f"test://{file_id}",
        mime_type="text/markdown",
        size_bytes=20,
        overwrite=overwrite,
        metadata={"kind": "copilot_skill", "description": "test"},
    )


# The key this release's code writes for a row with no organization; a row
# without one would be an older server's, which the rollout trigger places.
UNSCOPED_KEY = workspace_scope_key(None, None)


async def seed(
    workspace_id: str, count: int, folder: str = "/skills", origin: str | None = None
):
    await db.prisma.userworkspacefile.create_many(
        data=[
            {
                "workspaceId": workspace_id,
                "scopeKey": UNSCOPED_KEY,
                "name": "SKILL.md",
                "path": f"{folder}/skill-{i}/SKILL.md",
                "storagePath": f"test://{i}",
                "mimeType": "text/markdown",
                "sizeBytes": 20,
                "metadata": Json({"skill_origin": origin} if origin else {}),
            }
            for i in range(count)
        ]
    )


@asynccontextmanager
async def initially_repeatable_read_transaction():
    async with db.transaction() as tx:
        await tx.execute_raw("SET TRANSACTION ISOLATION LEVEL REPEATABLE READ")
        yield tx


@pytest.mark.asyncio(loop_scope="session")
@pytest.mark.parametrize("initially_repeatable_read", [False, True])
@pytest.mark.parametrize("origin", ["user", "marketplace"])
async def test_concurrent_new_roots_cannot_both_take_last_slot(
    workspace_id: str, initially_repeatable_read: bool, origin: str
):
    await seed(workspace_id, MAX_SKILLS_PER_EXPERT - 1, origin=origin)
    with (
        patch(
            "backend.data.workspace_skill.transaction",
            initially_repeatable_read_transaction,
        )
        if initially_repeatable_read
        else nullcontext()
    ):
        results = await asyncio.gather(
            *(
                publish_workspace_skill_file(
                    write(workspace_id, f"new-{i}").model_copy(
                        update={"metadata": {"skill_origin": origin}}
                    )
                )
                for i in range(8)
            )
        )
    assert sum(result.status == "stored" for result in results) == 1
    assert sum(result.status == "capacity" for result in results) == 7
    assert (
        await db.prisma.userworkspacefile.count(
            where={"workspaceId": workspace_id, "isDeleted": False}
        )
        == MAX_SKILLS_PER_EXPERT
    )


@pytest.mark.asyncio(loop_scope="session")
async def test_upserts_at_capacity_never_expose_a_free_slot(workspace_id: str):
    await seed(workspace_id, MAX_SKILLS_PER_EXPERT)
    existing = await db.prisma.userworkspacefile.find_first(
        where={
            "workspaceId": workspace_id,
            "path": "/skills/skill-0/SKILL.md",
            "isDeleted": False,
        }
    )
    assert existing is not None
    replacement = write(workspace_id, "skill-0")
    replaced, rejected = await asyncio.gather(
        publish_workspace_skill_file(replacement),
        publish_workspace_skill_file(write(workspace_id, "extra")),
    )
    assert replaced.status == "stored"
    assert replaced.file is not None
    assert replaced.file.id == replacement.file_id
    assert replaced.file.id != existing.id
    retired = await db.prisma.userworkspacefile.find_unique(where={"id": existing.id})
    assert retired is not None and retired.isDeleted
    assert replaced.file.storage_path == replacement.storage_path
    assert replaced.replaced_storage_path == existing.storagePath
    assert rejected.status == "capacity"
    assert (
        await db.prisma.userworkspacefile.count(
            where={"workspaceId": workspace_id, "isDeleted": False}
        )
        == MAX_SKILLS_PER_EXPERT
    )


@pytest.mark.asyncio(loop_scope="session")
async def test_personal_and_expert_folders_have_independent_capacity(workspace_id: str):
    await seed(workspace_id, MAX_SKILLS_PER_EXPERT)
    first, second = await asyncio.gather(
        publish_workspace_skill_file(
            write(workspace_id, "same-name", "/experts/first/skills")
        ),
        publish_workspace_skill_file(
            write(workspace_id, "same-name", "/experts/second/skills")
        ),
    )
    assert first.status == second.status == "stored"


@pytest.mark.asyncio(loop_scope="session")
async def test_another_users_workspace_has_independent_capacity(workspace_id: str):
    await seed(workspace_id, MAX_SKILLS_PER_EXPERT)
    other_user = str(uuid.uuid4())
    await db.prisma.user.create(
        data={"id": other_user, "email": f"capacity-{other_user}@example.com"}
    )
    try:
        other_workspace = await db.prisma.userworkspace.create(
            data={"userId": other_user}
        )
        result = await publish_workspace_skill_file(write(other_workspace.id, "first"))
        assert result.status == "stored"
        assert result.file is not None
        assert result.file.workspace_id == other_workspace.id
    finally:
        await db.prisma.user.delete(where={"id": other_user})


@pytest.mark.asyncio(loop_scope="session")
async def test_non_overwrite_rejection_preserves_root(workspace_id: str):
    original = await publish_workspace_skill_file(write(workspace_id, "same"))
    rejected = await publish_workspace_skill_file(
        write(workspace_id, "same", overwrite=False)
    )
    assert original.file is not None
    assert rejected.status == "exists"
    row = await db.prisma.userworkspacefile.find_unique(where={"id": original.file.id})
    assert row is not None
    assert row.storagePath == original.file.storage_path


@pytest.mark.asyncio(loop_scope="session")
async def test_failed_replacement_rolls_back_root_retirement(workspace_id: str):
    original = await publish_workspace_skill_file(write(workspace_id, "original"))
    other = await publish_workspace_skill_file(write(workspace_id, "other"))
    assert original.file is not None and other.file is not None
    replacement = write(workspace_id, "original").model_copy(
        update={"file_id": other.file.id}
    )
    with pytest.raises(UniqueViolationError):
        await publish_workspace_skill_file(replacement)
    row = await db.prisma.userworkspacefile.find_unique(where={"id": original.file.id})
    assert row is not None
    assert not row.isDeleted
    assert row.path == original.file.path
    assert row.storagePath == original.file.storage_path


@pytest.mark.asyncio(loop_scope="session")
async def test_nested_skill_files_and_deleted_roots_do_not_consume_slots(
    workspace_id: str,
):
    await seed(workspace_id, MAX_SKILLS_PER_EXPERT - 1)
    await db.prisma.userworkspacefile.create(
        data={
            "workspaceId": workspace_id,
            "scopeKey": UNSCOPED_KEY,
            "name": "SKILL.md",
            "path": "/skills/skill-0/references/SKILL.md",
            "storagePath": "test://nested",
            "mimeType": "text/markdown",
            "sizeBytes": 1,
        }
    )
    await db.prisma.userworkspacefile.create(
        data={
            "workspaceId": workspace_id,
            "scopeKey": UNSCOPED_KEY,
            "name": "SKILL.md",
            "path": "/skills/deleted/SKILL.md",
            "storagePath": "test://deleted",
            "mimeType": "text/markdown",
            "sizeBytes": 1,
            "isDeleted": True,
        }
    )
    result = await publish_workspace_skill_file(write(workspace_id, "last"))
    assert result.status == "stored"


@pytest.mark.asyncio(loop_scope="session")
async def test_manager_publishes_and_replaces_real_files_at_capacity(
    workspace_id: str, tmp_path: Path
):
    workspace = await db.prisma.userworkspace.find_unique(where={"id": workspace_id})
    assert workspace is not None
    manager = WorkspaceManager(workspace.userId, workspace_id)
    storage = LocalWorkspaceStorage(base_dir=str(tmp_path))
    with (
        patch(
            "backend.util.workspace.get_workspace_storage",
            AsyncMock(return_value=storage),
        ),
        patch(
            "backend.util.workspace.get_workspace_storage_limit_bytes",
            AsyncMock(return_value=1_000_000),
        ),
        patch("backend.util.workspace.scan_content_safe", AsyncMock()),
    ):
        original = await manager.write_file(
            b"old", "SKILL.md", path="/skills/existing/SKILL.md", overwrite=True
        )
        await seed(workspace_id, MAX_SKILLS_PER_EXPERT - 1)
        with pytest.raises(SkillLimitError):
            await manager.write_file(
                b"extra", "SKILL.md", path="/skills/extra/SKILL.md", overwrite=True
            )
        assert len(list(tmp_path.rglob("SKILL.md"))) == 1
        replacement = await manager.write_file(
            b"new", "SKILL.md", path="/skills/existing/SKILL.md", overwrite=True
        )
        assert replacement.id != original.id
        assert await manager.read_file_by_id(replacement.id) == b"new"
        with pytest.raises(FileNotFoundError):
            await manager.read_file_by_id(original.id)
        assert len(list(tmp_path.rglob("SKILL.md"))) == 1


@pytest.mark.asyncio(loop_scope="session")
@pytest.mark.parametrize(
    "full_origin,other_origin", [("user", "marketplace"), ("marketplace", "user")]
)
async def test_saved_and_installed_budgets_are_independent(
    workspace_id: str, full_origin: str, other_origin: str
):
    await seed(workspace_id, MAX_SKILLS_PER_EXPERT, origin=full_origin)
    request = write(workspace_id, "other-budget")
    request.metadata = {"skill_origin": other_origin}
    result = await publish_workspace_skill_file(request)
    assert result.status == "stored"
    assert (
        await db.prisma.userworkspacefile.count(
            where={"workspaceId": workspace_id, "isDeleted": False}
        )
        == MAX_SKILLS_PER_EXPERT + 1
    )


@pytest.mark.asyncio(loop_scope="session")
async def test_origin_transfer_requires_destination_budget_slot(workspace_id: str):
    await seed(workspace_id, MAX_SKILLS_PER_EXPERT, origin="user")
    installed = write(workspace_id, "installed")
    installed.metadata = {"skill_origin": "marketplace"}
    result = await publish_workspace_skill_file(installed)
    assert result.status == "stored"
    saved = write(workspace_id, "installed")
    saved.metadata = {"skill_origin": "user"}
    rejected = await publish_workspace_skill_file(saved)
    assert rejected.status == "capacity"
    row = await db.prisma.userworkspacefile.find_unique(where={"id": installed.file_id})
    assert row is not None and not row.isDeleted
    assert row.metadata == {"skill_origin": "marketplace"}


@pytest.mark.asyncio(loop_scope="session")
async def test_concurrent_marketplace_install_cannot_replace_owner_saved_root(
    workspace_id: str,
):
    saved = write(workspace_id, "same")
    saved.metadata = {"skill_origin": "user"}
    installed = write(workspace_id, "same")
    installed.metadata = {"skill_origin": "marketplace"}
    results = await asyncio.gather(
        publish_workspace_skill_file(saved), publish_workspace_skill_file(installed)
    )
    assert results[0].status == "stored"
    assert results[1].status in {"stored", "owned"}
    row = await db.prisma.userworkspacefile.find_first(
        where={"workspaceId": workspace_id, "path": saved.path, "isDeleted": False}
    )
    assert row is not None
    assert row.id == saved.file_id
    assert row.metadata == {"skill_origin": "user"}


@pytest.mark.asyncio(loop_scope="session")
async def test_marketplace_can_claim_legacy_root(workspace_id: str):
    original = await publish_workspace_skill_file(write(workspace_id, "legacy"))
    installed = write(workspace_id, "legacy")
    installed.metadata = {"skill_origin": "marketplace"}
    result = await publish_workspace_skill_file(installed)
    assert result.status == "stored"
    assert result.file is not None and original.file is not None
    assert result.file.id != original.file.id
    assert result.file.metadata == {"skill_origin": "marketplace"}


@pytest.mark.asyncio(loop_scope="session")
async def test_rename_cannot_publish_an_extra_root_at_capacity(workspace_id: str):
    await seed(workspace_id, MAX_SKILLS_PER_EXPERT)
    file = await db.prisma.userworkspacefile.create(
        data={
            "workspaceId": workspace_id,
            "scopeKey": UNSCOPED_KEY,
            "name": "draft.md",
            "path": "/skills/extra/draft.md",
            "storagePath": "test://draft",
            "mimeType": "text/markdown",
            "sizeBytes": 20,
        }
    )
    with pytest.raises(SkillLimitError):
        await rename_workspace_file(file.id, workspace_id, "SKILL.md")
    row = await db.prisma.userworkspacefile.find_unique(where={"id": file.id})
    assert row is not None and row.path == "/skills/extra/draft.md"


@pytest.mark.asyncio(loop_scope="session")
async def test_rename_and_new_publication_share_last_slot(workspace_id: str):
    await seed(workspace_id, MAX_SKILLS_PER_EXPERT - 1)
    file = await db.prisma.userworkspacefile.create(
        data={
            "workspaceId": workspace_id,
            "scopeKey": UNSCOPED_KEY,
            "name": "draft.md",
            "path": "/skills/renamed/draft.md",
            "storagePath": "test://draft",
            "mimeType": "text/markdown",
            "sizeBytes": 20,
        }
    )
    renamed, published = await asyncio.gather(
        rename_workspace_file(file.id, workspace_id, "SKILL.md"),
        publish_workspace_skill_file(write(workspace_id, "published")),
        return_exceptions=True,
    )
    assert not isinstance(published, BaseException)
    assert isinstance(renamed, (WorkspaceFile, SkillLimitError))
    assert (not isinstance(renamed, SkillLimitError)) + (
        published.status == "stored"
    ) == 1
    assert (
        await db.prisma.userworkspacefile.count(
            where={"workspaceId": workspace_id, "isDeleted": False, "name": "SKILL.md"}
        )
        == MAX_SKILLS_PER_EXPERT
    )


def sibling(workspace_id: str, path: str) -> WorkspaceSkillFile:
    file_id = str(uuid.uuid4())
    return WorkspaceSkillFile(
        file_id=file_id,
        name=path.rsplit("/", 1)[-1],
        path=path,
        storage_path=f"test://{file_id}",
        mime_type="text/markdown",
        size_bytes=3,
    )


async def live_paths(workspace_id: str, prefix: str) -> dict[str, str]:
    rows = await db.prisma.userworkspacefile.find_many(
        where={"workspaceId": workspace_id, "isDeleted": False}
    )
    return {row.path: row.storagePath for row in rows if row.path.startswith(prefix)}


@pytest.mark.xfail(
    strict=True,
    raises=AssertionError,
    reason="Release D removes this: The same skill path in two teams is refused (status 'taken') until "
    "data step 3 drops the old per-workspace path key "
    "(data_steps/20261219150000_data_step_3).",
)
@pytest.mark.asyncio(loop_scope="session")
async def test_package_replacement_preserves_other_team_files(workspace_id: str):
    org = await db.prisma.organization.create(
        data={"name": "Package scope", "slug": str(uuid.uuid4())}
    )
    try:
        workspace = await db.prisma.userworkspace.find_unique(
            where={"id": workspace_id}
        )
        assert workspace is not None
        await db.prisma.orgmember.create(
            data={"orgId": org.id, "userId": workspace.userId}
        )
        teams = [
            await db.prisma.team.create(data={"orgId": org.id, "name": name})
            for name in ("A", "B")
        ]
        originals = []
        for team in teams:
            await db.prisma.teammember.create(
                data={"teamId": team.id, "userId": workspace.userId}
            )
            root = write(workspace_id, "shared-path").model_copy(
                update={
                    "organization_id": org.id,
                    "team_id": team.id,
                    "files": [sibling(workspace_id, "/skills/shared-path/helper.py")],
                }
            )
            assert (await publish_workspace_skill_file(root)).status == "stored"
            originals.append(root)
        replacement = write(workspace_id, "shared-path").model_copy(
            update={
                "organization_id": org.id,
                "team_id": teams[0].id,
                "removed_paths": ["/skills/shared-path/helper.py"],
            }
        )
        assert (await publish_workspace_skill_file(replacement)).status == "stored"
        live = await db.prisma.userworkspacefile.find_many(
            where={"workspaceId": workspace_id, "isDeleted": False}
        )
        assert {(row.id, row.teamId) for row in live} == {
            (replacement.file_id, teams[0].id),
            (originals[1].file_id, teams[1].id),
            (originals[1].files[0].file_id, teams[1].id),
        }
        assert all(row.organizationId == org.id and row.scopeResolved for row in live)
    finally:
        await db.prisma.organization.delete(where={"id": org.id})


@pytest.mark.asyncio(loop_scope="session")
@pytest.mark.parametrize(
    "path",
    [
        "/skills/other/a.md",
        "/skills/pkg/SKILL.md",
        "/skills/pkg/../other/a.md",
        "/skills/pkgx/a.md",
    ],
)
async def test_package_files_must_sit_inside_their_package(
    workspace_id: str, path: str
):
    with pytest.raises(ValueError, match="inside the package"):
        await publish_workspace_skill_file(
            write(workspace_id, "pkg").model_copy(
                update={"files": [sibling(workspace_id, path)]}
            )
        )
    assert await live_paths(workspace_id, "/skills/") == {}


@pytest.mark.asyncio(loop_scope="session")
async def test_a_refused_root_leaves_its_package_files_alone(workspace_id: str):
    await seed(workspace_id, MAX_SKILLS_PER_EXPERT)
    await db.prisma.userworkspacefile.create(
        data={
            "workspaceId": workspace_id,
            "scopeKey": UNSCOPED_KEY,
            "name": "a.md",
            "path": "/skills/new/a.md",
            "storagePath": "test://old-a",
            "mimeType": "text/markdown",
            "sizeBytes": 3,
        }
    )
    result = await publish_workspace_skill_file(
        write(workspace_id, "new").model_copy(
            update={
                "files": [sibling(workspace_id, "/skills/new/a.md")],
                "removed_paths": ["/skills/new/b.md"],
            }
        )
    )
    assert result.status == "capacity"
    assert await live_paths(workspace_id, "/skills/new/") == {
        "/skills/new/a.md": "test://old-a"
    }


@pytest.mark.asyncio(loop_scope="session")
async def test_a_package_write_swaps_every_file_or_none(
    workspace_id: str, tmp_path: Path
):
    """Readers see the whole old package or the whole new one: a failed
    blob or a failed transaction leaves every file, and no stray blob."""
    workspace = await db.prisma.userworkspace.find_unique(where={"id": workspace_id})
    assert workspace is not None
    manager = WorkspaceManager(workspace.userId, workspace_id)
    storage = LocalWorkspaceStorage(base_dir=str(tmp_path))

    def package(root: bytes, files: dict[str, bytes], removed: list[str]):
        return dict(
            root=SkillPackageFile(
                path="/skills/pkg/SKILL.md", content=root, mime_type="text/markdown"
            ),
            files=[
                SkillPackageFile(path=f"/skills/pkg/{name}", content=content)
                for name, content in files.items()
            ],
            removed_paths=[f"/skills/pkg/{name}" for name in removed],
        )

    async def contents() -> dict[str, bytes]:
        paths = await live_paths(workspace_id, "/skills/pkg/")
        return {path: await manager.read_file(path) for path in sorted(paths)}

    def blobs() -> int:
        return sum(1 for p in tmp_path.rglob("*") if p.is_file())

    with (
        patch(
            "backend.util.workspace.get_workspace_storage",
            AsyncMock(return_value=storage),
        ),
        patch(
            "backend.util.workspace.get_workspace_storage_limit_bytes",
            AsyncMock(return_value=1_000_000),
        ),
        patch("backend.util.workspace.scan_content_safe", AsyncMock()),
        patch(
            "backend.api.features.workspace.embeddings.delete_workspace_file_embedding",
            AsyncMock(),
        ),
    ):
        changes = []
        await manager.write_skill_package(
            **package(b"v1", {"a.md": b"a1", "b.md": b"b1"}, []),
            on_change=lambda: changes.append("published"),
        )
        assert changes == ["published"]
        before, stored = await contents(), blobs()
        update = package(b"v2", {"a.md": b"a2", "c.md": b"c2"}, ["b.md"])

        real_store = storage.store
        calls = 0

        async def fail_second_blob(**kwargs):
            nonlocal calls
            calls += 1
            if calls == 2:
                raise RuntimeError("storage unavailable")
            return await real_store(**kwargs)

        with patch.object(storage, "store", side_effect=fail_second_blob):
            with pytest.raises(RuntimeError, match="storage unavailable"):
                await manager.write_skill_package(**update)
        assert (await contents(), blobs()) == (before, stored)

        with patch(
            "backend.data.workspace_skill._replace_root",
            AsyncMock(side_effect=RuntimeError("database unavailable")),
        ):
            with pytest.raises(RuntimeError, match="database unavailable"):
                await manager.write_skill_package(**update)
        assert (await contents(), blobs()) == (before, stored)

        await manager.write_skill_package(**update)
        assert await contents() == {
            "/skills/pkg/SKILL.md": b"v2",
            "/skills/pkg/a.md": b"a2",
            "/skills/pkg/c.md": b"c2",
        }
        assert blobs() == 3


@pytest.mark.asyncio(loop_scope="session")
@pytest.mark.parametrize(
    "saved, unreadable, target_origin, origin",
    [
        (MAX_SKILLS_PER_EXPERT - 1, 0, None, "user"),
        (MAX_SKILLS_PER_EXPERT - 1, 1, None, "user"),
        (MAX_SKILLS_PER_EXPERT, 0, "user", "user"),
        (MAX_SKILLS_PER_EXPERT, 0, "marketplace", "user"),
        (MAX_SKILLS_PER_EXPERT, 0, None, "marketplace"),
    ],
    ids=[
        "one-left",
        "unreadable-root-fills-it",
        "update",
        "budget-move",
        "other-budget",
    ],
)
async def test_room_is_what_the_publication_decides(
    workspace_id: str, saved: int, unreadable: int, target_origin, origin: str
):
    """Learning asks before it saves a new skill; the answer must match the
    publication's own capacity decision, unreadable roots included."""
    await seed(workspace_id, saved - (1 if target_origin else 0), origin="user")
    for i in range(unreadable):
        await db.prisma.userworkspacefile.create(
            data={
                "workspaceId": workspace_id,
                "scopeKey": UNSCOPED_KEY,
                "name": "SKILL.md",
                "path": f"/skills/unreadable-{i}/SKILL.md",
                "storagePath": f"test://unreadable-{i}",
                "mimeType": "text/markdown",
                "sizeBytes": 1,
            }
        )
    if target_origin:
        await db.prisma.userworkspacefile.create(
            data={
                "workspaceId": workspace_id,
                "scopeKey": UNSCOPED_KEY,
                "name": "SKILL.md",
                "path": "/skills/target/SKILL.md",
                "storagePath": "test://target",
                "mimeType": "text/markdown",
                "sizeBytes": 1,
                "metadata": Json({"skill_origin": target_origin}),
            }
        )
    room = await skill_root_has_room(workspace_id, "/skills/target/SKILL.md", origin)
    published = await publish_workspace_skill_file(
        write(workspace_id, "target").model_copy(
            update={"metadata": {"skill_origin": origin}}
        )
    )
    assert room == (published.status == "stored")
